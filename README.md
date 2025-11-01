# HumanEval-Style SFT (LoRA) + PPO Attempt for Llama-3-8B-Instruct

**Goal:** Improve **pass@1** on code generation.  
**Approach:** Build a **synthetic HumanEval-style** dataset with **GPT-5** (teacher) that returns **function-body-only** solutions; train **Meta-Llama-3-8B-Instruct** with **LoRA** (LLaMA-Factory); evaluate with the **official HumanEval harness**.  
We also **attempted PPO** (TRL + DeepSpeed ZeRO-3) on **MBPP → HumanEval-style** with unit-test rewards; runs hit **CUDA OOM** on a single 24-GB GPU (mitigations documented).

---

## Highlights
- **Synthetic data:** GPT-5 generates new HumanEval-format tasks + body-only solutions.
- **Strict target:** model learns to emit *only* the function body (no `def`, no backticks).
- **SFT:** LoRA on Llama-3-8B-Instruct via **LLaMA-Factory**.
- **Eval:** Greedy decoding → **HumanEval harness** → pass@1.
- **PPO attempt:** TRL PPO on MBPP→HumanEval-style with sandboxed unit-test rewards (OOM on 24-GB).

