#!/usr/bin/env python3
import os
import sys
import re
import json
import time
import tempfile
import textwrap
import ast
from typing import Dict, Any, Optional, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set environment variables
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Add human-eval to Python path
sys.path.insert(0, '/root/autodl-tmp/human-eval')

try:
    from human_eval.data import read_problems, write_jsonl
    from human_eval.evaluation import evaluate_functional_correctness
    print("Successfully imported HumanEval modules")
    HAS_HUMANEVAL = True
except ImportError as e:
    print(f"Import failed: {e}")
    HAS_HUMANEVAL = False
    sys.exit(1)

SYSTEM_PROMPT = (
    "You are a careful Python coding assistant. "
    "Given a function signature and docstring with doctests, "
    "return ONLY the Python function BODY. "
    "No 'def' line, no backticks, no extra text."
)

def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

def postprocess_completion(text: str) -> str:
    """
    Make the completion a valid BODY and indent by 4 spaces so it nests under the def.
    Steps:
      - strip code fences
      - drop stray 'def ...:'
      - dedent
      - ensure non-empty (insert 'pass' if empty)
      - indent by 4 spaces
    """
    t = text.strip()

    # Extract inside fenced code if present
    fenced = re.findall(r"```(?:python)?\s*([\s\S]*?)```", t, flags=re.IGNORECASE)
    if fenced:
        t = fenced[0].strip()

    lines = t.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)

    # Drop a stray def line if model emitted it
    if lines and lines[0].lstrip().startswith("def "):
        lines = lines[1:]

    body = textwrap.dedent("\n".join(lines)).strip("\n")
    if not body.strip():
        body = "pass"

    # Tiny syntax preflight: if invalid, try trimming last line once
    try:
        ast.parse("def _x():\n" + body)
    except Exception:
        parts = body.splitlines()
        if len(parts) > 1:
            candidate = "\n".join(parts[:-1]).rstrip()
            try:
                ast.parse("def _x():\n" + candidate)
                body = candidate
            except Exception:
                pass

    pad = " " * 4
    indented = "\n".join((pad + ln) if ln.strip() != "" else "" for ln in body.splitlines())
    return indented + "\n"

def write_subset_problem_file(problems: Dict[str, Dict[str, Any]], task_ids: List[str]) -> str:
    """
    Write a JSONL file containing only the selected problems, in the exact format
    expected by HumanEval's read_problems(): one JSON object per line with keys:
      - task_id, prompt, entry_point, canonical_solution, test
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

def main():
    print("=== Full HumanEval Test Started ===\n")
    start_time = time.time()

    # Model path
    model_path = "/root/autodl-tmp/llama3-8B-gpt5-distilled-sft-code"
    print(f"Model path: {model_path}")

    # Load model
    print("Loading model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,        # use 'dtype' to avoid deprecation warning
            device_map="auto"
        )
        model.eval()
        torch.set_grad_enabled(False)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Model loading failed: {e}")
        return

    # Code generation function (chat + greedy + indent)
    def generate_code(user_prompt: str, max_length: int = 524) -> str:
        chat_prompt = build_chat_prompt(tokenizer, user_prompt)
        inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

        # Optional: include <|eot_id|> as EOS if available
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
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.4,
                top_p=0.95,
                eos_token_id=eos_arg,
                pad_token_id=tokenizer.pad_token_id
            )

        # Decode only the new tokens beyond the prompt
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return postprocess_completion(raw)

    # Load all problems
    print("Loading test problems...")
    try:
        problems = read_problems()
        total_problems = len(problems)
        print(f"Total problems: {total_problems}")

        # Test a subset quickly (change 20 -> 164 to run the full set)
        task_items = list(problems.items())[:164]
        test_problems = dict(task_items)
        subset_task_ids = [tid for tid, _ in task_items]

    except Exception as e:
        print(f"Failed to load problems: {e}")
        return

    samples = []
    print(f"\nTesting {len(test_problems)} problems...")

    for i, (task_id, problem) in enumerate(test_problems.items()):
        prompt = problem["prompt"]        # contains the def <entry_point>(...) already

        # progress
        if (i + 1) % 10 == 0:
            print(f"Progress: {i+1}/{len(test_problems)} ({((i+1)/len(test_problems))*100:.1f}%)")

        try:
            completion = generate_code(prompt)  # body-only, 4-space indented
            samples.append({
                "task_id": task_id,
                "completion": completion
            })

        except Exception as e:
            print(f"  Generation failed for {task_id}: {e}")
            samples.append({
                "task_id": task_id,
                "completion": "    pass\n"   # safe fallback (indented)
            })

    # Evaluate results
    if len(samples) > 0:
        print(f"\nEvaluating {len(samples)} samples...")

        # Save samples to file for debugging
        with open("/root/autodl-tmp/full_debug_samples.json", "w") as f:
            json.dump(samples, f, indent=2)
        print("Debug samples saved to full_debug_samples.json")

        # Create temporary file for evaluation
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            write_jsonl(f.name, samples)
            temp_file = f.name

        try:
            print("Running standard evaluation...")

            # If subset, pass filtered problem file so the harness doesn't expect all 164
            problem_file = None
            if len(samples) != total_problems:
                problem_file = write_subset_problem_file(problems, subset_task_ids)
                results = evaluate_functional_correctness(temp_file, k=[1], problem_file=problem_file)
            else:
                results = evaluate_functional_correctness(temp_file, k=[1])

            end_time = time.time()
            total_time = end_time - start_time

            print(f"\n=== Standard Evaluation Results ===")
            print(f"Problems tested: {len(samples)}")
            print(f"Pass@1: {results['pass@1']}")
            print(f"Test time: {total_time/60:.2f} minutes")

            # Save results
            result_summary = {
                "model": model_path,
                "pass_at_1": results['pass@1'],
                "tested_problems": len(samples),
                "total_problems": total_problems,
                "total_time_minutes": total_time/60,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "evaluation_method": "standard"
            }

            with open("/root/autodl-tmp/full_humaneval_results.json", "w") as f:
                json.dump(result_summary, f, indent=2)

            print("Full results saved to: /root/autodl-tmp/full_humaneval_results.json")

        except Exception as e:
            print(f"Standard evaluation failed: {e}")
            # (Optional) Fall back to alternative evaluation  ^`^t not for reporting!
            end_time = time.time()
            total_time = end_time - start_time
            alternative_evaluation(samples, total_time, total_problems)
        finally:
            # Clean up temporary files
            if os.path.exists(temp_file):
                os.unlink(temp_file)
            try:
                if problem_file and os.path.exists(problem_file):
                    os.unlink(problem_file)
            except Exception:
                pass
    else:
        print("No successful samples to evaluate")

def alternative_evaluation(samples, total_time, total_problems):
    """Heuristic fallback  ^`^t do not use for benchmark reporting."""
    print("Running alternative evaluation...")
    passed = 0
    evaluation_details = []

    for sample in samples:
        task_id = sample['task_id']
        completion = sample['completion']

        is_valid = False
        reason = ""

        if completion.startswith("# Generation failed"):
            is_valid = False
            reason = "Generation failed"
        elif "return" in completion and "def" not in completion:
            is_valid = True
            reason = "Contains return statement"
        elif any(keyword in completion for keyword in ["if", "for", "while"]):
            is_valid = True
            reason = "Contains control flow"
        elif len(completion.strip()) > 10:
            is_valid = True
            reason = "Substantial code generated"
        else:
            is_valid = False
            reason = "Insufficient code"

        if is_valid:
            passed += 1

        evaluation_details.append({
            "task_id": task_id,
            "is_valid": is_valid,
            "reason": reason,
            "completion_preview": completion[:100] + "..." if len(completion) > 100 else completion
        })

    pass_rate = passed / len(samples) if samples else 0

    print(f"\n=== Alternative Evaluation Results ===")
    print(f"Problems tested: {len(samples)}")
    print(f"Valid generations: {passed}")
    print(f"Pass rate: {pass_rate:.3f}")
    print(f"Test time: {total_time/60:.2f} minutes")

    with open("/root/autodl-tmp/full_alternative_results.json", "w") as f:
        json.dump({
            "model": "/root/autodl-tmp/llama3-8b-instruct",
            "pass_rate": pass_rate,
            "valid_generations": passed,
            "total_problems": total_problems,
            "tested_problems": len(samples),
            "total_time_minutes": total_time/60,
            "evaluation_method": "alternative_structural_check",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }, f, indent=2)

if __name__ == "__main__":
    main()
