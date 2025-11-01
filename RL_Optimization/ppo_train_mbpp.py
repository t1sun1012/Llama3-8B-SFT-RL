#!/usr/bin/env python3
import os, re, json, time, argparse, textwrap, ast, multiprocessing as mp
import resource  # Linux only; OK on your box
from typing import List, Dict, Any

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, set_seed
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead, create_reference_model

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SYSTEM_DEFAULT = (
    "You are a careful Python coding assistant. "
    "Given a function signature and docstring with doctests, "
    "return ONLY the Python function BODY. No 'def' line, no backticks, no extra text."
)

# --------------------- Prompt + postprocess ---------------------
def build_chat_prompt(tokenizer, user_prompt: str, system_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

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

# --------------------- Sandboxed exec for rewards ---------------------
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
        q.put((True, ""))
    except Exception as e:
        q.put((False, repr(e)))

def run_code_with_timeout(program: str, tests: str, timeout_s: float = 3.0) -> float:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_exec_worker, args=(program, tests, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(0.2)
        return 0.0
    try:
        ok, _ = q.get_nowait()
        return 1.0 if ok else 0.0
    except Exception:
        return 0.0

def score_with_test_list(program: str, test_imports: str, test_list: List[str], per_test_timeout: float = 2.0) -> float:
    if not test_list:
        return run_code_with_timeout(program, test_imports, per_test_timeout)
    passed = 0
    for t in test_list:
        tests = (test_imports + "\n" + t).strip() if test_imports else t
        ok = run_code_with_timeout(program, tests, timeout_s=per_test_timeout)
        passed += 1 if ok > 0.5 else 0
    return passed / max(len(test_list), 1)

# --------------------- Utils ---------------------
def clamp_ctx_len(tokenizer, default_ctx=8192) -> int:
    raw = getattr(tokenizer, "model_max_length", None)
    try:
        v = int(raw) if raw is not None else default_ctx
        if v > 10_000_000:   # sentinel for "unlimited"
            return default_ctx
        return v
    except Exception:
        return default_ctx

def parse_args():
    ap = argparse.ArgumentParser("TRL PPO on MBPP (HumanEval-style) with DS ZeRO-3 on 2×4090")
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--dataset_path", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--use_chat_template", type=lambda x: str(x).lower() in {"1","true","t","yes","y"}, default=True)
    ap.add_argument("--system_prompt", type=str, default=SYSTEM_DEFAULT)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=2)         # GLOBAL batch (matches accelerate YAML)
    ap.add_argument("--mini_batch_size", type=int, default=1)     # PPO minibatch size
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--learning_rate", type=float, default=5e-6)
    ap.add_argument("--target_kl", type=float, default=0.1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=1)
    ap.add_argument("--save_freq", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()

# --------------------- Main ---------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ctx_len = clamp_ctx_len(tokenizer, 8192)
    max_prompt_len = max(64, ctx_len - args.max_new_tokens - 16)
    tokenizer.model_max_length = ctx_len
    tokenizer.truncation_side = "left"

    # Dataset
    raw = load_dataset("json", data_files=args.dataset_path, split="train")

    def to_query(ex, idx):
        up = ex["prompt"].rstrip() + "\n"
        q = build_chat_prompt(tokenizer, up, args.system_prompt) if args.use_chat_template else up
        return {
            "query": q[:max_prompt_len],
            "source_index": int(idx)  # we will look back into `raw` to run tests
        }

    ds = raw.map(to_query, with_indices=True, remove_columns=[])  # keep raw columns around if you want

    # Policy & Ref (no CPU/disk offload for params; DS will shard across GPUs)
    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.float16
    )
    # Gradient checkpointing (saves memory; ok for training, no effect in generation gather)
    try:
        if hasattr(policy, "pretrained_model"):
            policy.pretrained_model.gradient_checkpointing_enable()
        else:
            policy.gradient_checkpointing_enable()
    except Exception:
        pass

    ref_model = create_reference_model(policy)  # frozen copy for KL

    # PPO config — do NOT pass gradient_accumulation_steps inside accelerator_kwargs
    ppo_cfg = PPOConfig(
        model_name=args.model_name_or_path,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        ppo_epochs=args.ppo_epochs,
        target_kl=args.target_kl,
        adap_kl_ctrl=True,
        optimize_cuda_cache=True,
        accelerator_kwargs={
            # DeepSpeed & grad_accum are taken from accelerate YAML
            "mixed_precision": "fp16",
            "step_scheduler_with_optimizer": False,
        },
        seed=args.seed,
        project_kwargs=None,
        tracker_project_name=None,
    )

    trainer = PPOTrainer(
        config=ppo_cfg,
        model=policy,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=ds,
        data_collator=None,
    )

    # Generation settings (keep memory modest)
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    device = trainer.accelerator.device
    step = 0
    t0 = time.time()

    for batch in trainer.dataloader:
        queries: List[str] = batch["query"]
        idxs = batch["source_index"]
        if isinstance(idxs, torch.Tensor):
            idxs = idxs.tolist()

        # Encode queries into 1D tensors
        query_tensors = [
            trainer.tokenizer(q, return_tensors="pt", truncation=True, max_length=max_prompt_len).input_ids[0].to(device)
            for q in queries
        ]

        # Generate responses (DS ZeRO-3 will temporarily all-gather weights; keep max_new_tokens small)
        with torch.no_grad():
            response_tensors = trainer.generate(query_tensors, **gen_kwargs)

        texts = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
        bodies = [to_body_only(t) for t in texts]

        # Compute rewards from tests
        rewards = []
        for i, ridx in enumerate(idxs):
            ex = raw[int(ridx)]
            program = stitch_program(ex, bodies[i])
            test_imports = ex.get("test_imports", "") or ""
            test_list = ex.get("test_list", None)
            if test_list:
                score = score_with_test_list(program, test_imports, test_list, per_test_timeout=2.0)
            else:
                tests = (test_imports + "\n" + (ex.get("test","") or "")).strip()
                score = run_code_with_timeout(program, tests, timeout_s=3.0)
            rewards.append(torch.tensor(float(score), device=device))

        # PPO optimization step
        stats = trainer.step(query_tensors, response_tensors, rewards)

        if trainer.accelerator.is_main_process and (step % 20 == 0):
            avg_r = float(torch.stack(rewards).mean().item()) if rewards else 0.0
            kl = stats.get("objective/kl", float("nan"))
            print(f"[step {step}] reward={avg_r:.3f} kl={kl:.4f}")

        step += 1
        if step >= args.max_steps:
            break

    if trainer.accelerator.is_main_process:
        trainer.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Done. Saved PPO policy to {args.output_dir} (elapsed {(time.time()-t0)/60:.2f} min)")

if __name__ == "__main__":
    main()
