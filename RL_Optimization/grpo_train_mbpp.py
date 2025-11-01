#!/usr/bin/env python3
import os, re, json, time, argparse, textwrap, ast, multiprocessing as mp, resource
from typing import List, Dict, Any

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOTrainer, GRPOConfig

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SYSTEM_DEFAULT = (
    "You are a careful Python coding assistant. "
    "Given a function signature and docstring with doctests, "
    "return ONLY the Python function BODY. No 'def' line, no backticks, no extra text."
)

# ---------- prompt / code helpers ----------
def build_chat_prompt(tokenizer, user_prompt: str, system_prompt: str) -> str:
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def strip_code_fences(s: str) -> str:
    s = s.strip()
    m = re.findall(r"```(?:python)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE)
    return (m[0].strip() if m else s)

def to_body_only(raw: str) -> str:
    t = strip_code_fences(raw)
    lines = t.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].lstrip().startswith("def "):
        lines = lines[1:]
    body = textwrap.dedent("\n".join(lines)).strip("\n")
    if not body.strip():
        body = "pass"
    try:
        ast.parse("def _x():\n" + body)
    except Exception:
        body = "pass"
    return body

def indent4(body: str) -> str:
    pad = " " * 4
    return "\n".join((pad + ln) if ln.strip() else "" for ln in body.splitlines()) + "\n"

def stitch_program(example: Dict[str, Any], body: str) -> str:
    dl = example.get("def_line")
    if isinstance(dl, str) and dl.strip().startswith("def "):
        return f"{dl}\n{indent4(body)}"
    prompt = example["prompt"]
    if prompt.rstrip().endswith("pass"):
        prompt = re.sub(r"\bpass\s*\Z", "", prompt.rstrip())
    return prompt + indent4(body)

# ---------- safe execution for tests ----------
def _limit_resources(cpu_seconds=2, mem_mb=512):
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024))
    except Exception:
        pass

def _exec_worker(code: str, tests: str, q: mp.Queue):
    try:
        _limit_resources()
    except Exception:
        pass
    glb: Dict[str, Any] = {"__name__": "__main__"}
    try:
        exec(code, glb, glb)
        if tests:
            exec(tests, glb, glb)
        q.put(1.0)
    except Exception:
        q.put(0.0)

def run_tests_with_timeout(program: str, tests: str, timeout_s: float = 3.0) -> float:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_exec_worker, args=(program, tests, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(0.2)
        return 0.0
    try:
        return float(q.get_nowait())
    except Exception:
        return 0.0

def score_with_test_list(program: str, test_imports: str, test_list: List[str], per_test_timeout: float = 2.0) -> float:
    if not test_list:
        return run_tests_with_timeout(program, test_imports, per_test_timeout)
    passed = 0
    for t in test_list:
        tests = (test_imports + "\n" + t).strip() if test_imports else t
        ok = run_tests_with_timeout(program, tests, timeout_s=per_test_timeout)
        passed += 1 if ok > 0.5 else 0
    return passed / max(len(test_list), 1)

def clamp_ctx_len(tokenizer, default_ctx=8192) -> int:
    raw = getattr(tokenizer, "model_max_length", None)
    try:
        v = int(raw) if raw is not None else default_ctx
        if v > 10_000_000:
            return default_ctx
        return v
    except Exception:
        return default_ctx

# ---------- DeepSpeed resolution ----------
def resolve_deepspeed_config(args) -> dict:
    # 1) CLI --deepspeed (path or JSON string)
    if getattr(args, "deepspeed", None):
        if isinstance(args.deepspeed, str) and os.path.isfile(args.deepspeed):
            with open(args.deepspeed) as f:
                ds = json.load(f)
        else:
            try:
                ds = json.loads(args.deepspeed)
            except Exception:
                ds = None
        if ds:
            ds["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
            ds["gradient_accumulation_steps"] = args.gradient_accumulation_steps
            return ds

    # 2) Accelerate env hook (if provided)
    env_file = os.environ.get("ACCELERATE_DEEPSPEED_CONFIG_FILE", None)
    if env_file and os.path.isfile(env_file):
        with open(env_file) as f:
            ds = json.load(f)
        ds["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
        ds["gradient_accumulation_steps"] = args.gradient_accumulation_steps
        return ds

    # 3) Fallback: a safe ZeRO-3 dict for 2×4090
    return {
        "train_batch_size": max(1, 2 * args.per_device_train_batch_size * args.gradient_accumulation_steps),
        "train_micro_batch_size_per_gpu": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": 3,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": 50000000,
            "stage3_prefetch_bucket_size": 50000000,
            "stage3_param_persistence_threshold": 1000000,
            "round_robin_gradients": True
        },
        "bf16": {"enabled": True},
        "fp16": {"enabled": False},
        "flops_profiler": {"enabled": False}
    }

# ---------- args ----------
def parse_args():
    ap = argparse.ArgumentParser("TRL GRPO on MBPP (HumanEval style) with ZeRO-3 on 2×4090")
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--dataset_path", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--use_chat_template", type=lambda x: str(x).lower() in {"1","true","t","yes","y"}, default=True)
    ap.add_argument("--system_prompt", type=str, default=SYSTEM_DEFAULT)

    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=1)
    ap.add_argument("--learning_rate", type=float, default=5e-6)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--num_generations", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--deepspeed", type=str, default=None)  # optional path/JSON string
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    ctx_len = clamp_ctx_len(tokenizer, 8192)
    max_prompt_len = max(64, ctx_len - args.max_new_tokens - 16)

    raw = load_dataset("json", data_files=args.dataset_path, split="train")

    def to_prompt_row(ex):
        prompt_txt = ex["prompt"].rstrip() + "\n"
        q = build_chat_prompt(tokenizer, prompt_txt, args.system_prompt) if args.use_chat_template else prompt_txt
        return {
            "prompt": q[: max_prompt_len],
            "test": ex.get("test", ""),
            "test_list": ex.get("test_list", None),
            "test_imports": ex.get("test_imports", ""),
            "def_line": ex.get("def_line", None),
            "_raw_prompt": ex["prompt"]
        }

    ds = raw.map(to_prompt_row, remove_columns=[])

    # *** CRITICAL: ensure ZeRO-3 is active in Trainer before device move ***
    ds_conf = resolve_deepspeed_config(args)

    policy = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager"
    )
    try:
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False
    except Exception:
        pass

    grpo_cfg = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        bf16=True, fp16=False,
        gradient_checkpointing=True,
        remove_unused_columns=False,

        # sampling
        num_generations=args.num_generations,
        max_prompt_length=512,
        max_completion_length=args.max_new_tokens,
        ds3_gather_for_generation=False,  # avoid all-gather spikes
        temperature=args.temperature,
        top_p=args.top_p,

        # pure RL (no KL)
        beta=0.0,
        num_iterations=1,
        importance_sampling_level="token",

        # <-- Hands the DS config to HF Trainer so it shards BEFORE .to(device)
        deepspeed=ds_conf
    )

    def mbpp_reward_fn(completions: List[str], **cols) -> List[float]:
        tests = cols.get("test", [""] * len(completions))
        test_lists = cols.get("test_list", [None] * len(completions))
        test_imports = cols.get("test_imports", [""] * len(completions))
        def_lines = cols.get("def_line", [None] * len(completions))
        raw_prompts = cols.get("_raw_prompt", [""] * len(completions))
        rewards: List[float] = []
        for comp, t, tlist, timport, dl, rp in zip(completions, tests, test_lists, test_imports, def_lines, raw_prompts):
            body = to_body_only(comp)
            example = {"prompt": rp, "def_line": dl}
            program = stitch_program(example, body)
            if tlist:
                score = score_with_test_list(program, timport or "", tlist, per_test_timeout=2.0)
            else:
                tests_all = (timport + "\n" + (t or "")).strip()
                score = run_tests_with_timeout(program, tests_all, timeout_s=3.0)
            rewards.append(float(score))
        return rewards

    trainer = GRPOTrainer(
        model=policy,
        args=grpo_cfg,
        reward_funcs=[mbpp_reward_fn],
        train_dataset=ds,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done. Saved GRPO policy to:", args.output_dir)

if __name__ == "__main__":
    main()
