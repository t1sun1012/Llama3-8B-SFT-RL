#!/usr/bin/env python3
import os
import sys
import re
import json
import time
import argparse
import tempfile
import textwrap
from typing import Dict, Any, Optional, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# -----------------------------------------------------------------------------
# Env & imports
# -----------------------------------------------------------------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/human-eval")  # change if your HumanEval path differs

try:
    from human_eval.data import read_problems, write_jsonl
    from human_eval.evaluation import evaluate_functional_correctness
except Exception as e:
    print(f"[!] Failed to import HumanEval: {e}")
    sys.exit(1)

SYSTEM_PROMPT = (
    "You are a careful Python coding assistant. "
    "Given a function signature and docstring with doctests, "
    "return ONLY the Python function BODY. "
    "No 'def' line, no backticks, no extra text."
)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def postprocess_completion(text: str) -> str:
    """
    Sanitize to a valid function BODY and indent it by 4 spaces so that
    (prompt + completion) is valid Python inside `def ...:`.
    Steps:
      - strip code fences
      - drop a stray 'def ...:' line
      - dedent
      - ensure non-empty (insert 'pass' if empty)
      - indent by 4 spaces
    """
    t = text.strip()

    # Extract fenced block if present
    fenced = re.findall(r"```(?:python)?\s*([\s\S]*?)```", t, flags=re.IGNORECASE)
    if fenced:
        t = fenced[0].strip()

    lines = t.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)

    # Drop leading 'def ...:' if the model emitted it
    if lines and lines[0].lstrip().startswith("def "):
        lines = lines[1:]

    body = textwrap.dedent("\n".join(lines)).strip("\n")
    if not body.strip():
        body = "pass"

    pad = " " * 4
    indented = "\n".join((pad + ln) if ln.strip() != "" else "" for ln in body.splitlines())

    return indented + "\n"


def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True  # adds assistant header for Llama-3 template
    )


def generate_body_only(tokenizer, model, prompt_text: str, max_new_tokens: int = 256) -> str:
    chat_prompt = build_chat_prompt(tokenizer, prompt_text)
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

    # Optional: include <|eot_id|> as an EOS if available
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    try:
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != -1:
            eos_ids.append(eot_id)
    except Exception:
        pass
    eos_arg = (eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None))

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy for pass@1
            eos_token_id=eos_arg,
            pad_token_id=tokenizer.pad_token_id,
        )

    # only the new tokens
    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return postprocess_completion(raw)


def write_subset_problem_file(problems: Dict[str, Dict[str, Any]], task_ids: List[str]) -> str:
    """
    Write a JSONL file containing only the selected problems, in the exact format
    expected by HumanEval's read_problems(): one JSON object per line with keys:
      - task_id
      - prompt
      - entry_point
      - canonical_solution
      - test
    """
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    try:
        for tid in task_ids:
            prob = problems[tid]
            row = {
                "task_id": tid,
                "prompt": prob["prompt"],
                "entry_point": prob["entry_point"],
                "canonical_solution": prob["canonical_solution"],
                "test": prob["test"],
            }
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        tmp.close()
    return tmp.name

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pass@1 on HumanEval with a chat system prompt (Llama-3 template)."
    )
    parser.add_argument("--model_path", type=str, required=True,
                        help="HF path or local dir of the (fine-tuned) model, e.g. /root/.../llama3-8B-gpt5-distilled-sft-code")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_problems", type=int, default=None,
                        help="Limit number of problems for a quick test (default: all).")
    parser.add_argument("--save_prefix", type=str, default="/root/autodl-tmp",
                        help="Where to save samples/results json files.")
    args = parser.parse_args()

    start_time = time.time()
    print("=== HumanEval Evaluation (pass@1) ===")
    print(f"Model: {args.model_path}")

    # Load model & tokenizer
    print("[*] Loading model/tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float16,         # use `dtype` to avoid deprecation warning
        device_map="auto",
    )
    model.eval()
    torch.set_grad_enabled(False)
    print("[*] Loaded.")

    # Load problems
    print("[*] Loading HumanEval problems...")
    problems: Dict[str, Dict[str, Any]] = read_problems()
    task_ids = list(problems.keys())
    if args.max_problems is not None:
        task_ids = task_ids[: args.max_problems]
    print(f"[*] Total: {len(task_ids)} problems")

    # Generate
    samples = []
    for i, task_id in enumerate(task_ids, 1):
        prompt = problems[task_id]["prompt"]
        try:
            completion = generate_body_only(tokenizer, model, prompt, args.max_new_tokens)
        except Exception as e:
            print(f"[!] Generation failed for {task_id}: {e}")
            completion = "    pass\n"  # safe fallback (already indented)

        samples.append({"task_id": task_id, "completion": completion})

        if i % 10 == 0 or i == len(task_ids):
            print(f"    progress: {i}/{len(task_ids)}")

    # Save debug samples
    os.makedirs(args.save_prefix, exist_ok=True)
    samples_path = os.path.join(args.save_prefix, "humaneval_samples_body_only.json")
    with open(samples_path, "w") as f:
        json.dump(samples, f, indent=2)
    print(f"[*] Wrote samples: {samples_path}")

    # Write JSONL for harness
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmpf:
        write_jsonl(tmpf.name, samples)
        tmp_jsonl = tmpf.name
    print(f"[*] Temp JSONL: {tmp_jsonl}")

    # Evaluate (if subset, pass a filtered problem_file)
    print("[*] Running official evaluation (pass@1)...")
    problem_file: Optional[str] = None
    try:
        if args.max_problems is not None:
            problem_file = write_subset_problem_file(problems, task_ids)
            results = evaluate_functional_correctness(tmp_jsonl, k=[1], problem_file=problem_file)
        else:
            results = evaluate_functional_correctness(tmp_jsonl, k=[1])
    finally:
        if problem_file and os.path.exists(problem_file):
            os.unlink(problem_file)

    elapsed = time.time() - start_time

    print("\n=== Results ===")
    print(f"Problems tested: {len(samples)}")
    print(f"Pass@1: {results['pass@1']:.3f}")
    print(f"Time: {elapsed/60:.2f} minutes")

    # Save summary
    out_summary = {
        "model": args.model_path,
        "pass_at_1": float(results["pass@1"]),
        "tested_problems": len(samples),
        "total_time_minutes": elapsed / 60.0,
        "max_new_tokens": args.max_new_tokens,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "subset_evaluated": bool(args.max_problems),
    }
    summary_path = os.path.join(args.save_prefix, "humaneval_results_pass1.json")
    with open(summary_path, "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"[*] Saved summary: {summary_path}")

    # Cleanup JSONL
    try:
        if os.path.exists(tmp_jsonl):
            os.unlink(tmp_jsonl)
    except OSError:
        pass


if __name__ == "__main__":
    main()
