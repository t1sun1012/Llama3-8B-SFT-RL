import os
import sys
import torch
import json
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'human-eval'))
from human_eval.data import read_problems
from human_eval.evaluation import evaluate_functional_correctness

def main():
    print("=== HumanEval 完整测试开始 ===\n")
    start_time = time.time()
    
    # 模型路径
    model_path = "/root/autodl-tmp/llama3-8b-mbppplus-he-sft-lora"
    print(f"模型路径: {model_path}")
    
    # 加载模型
    print("正在加载模型...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 代码生成函数
    def generate_code(prompt, max_length=512):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        completion = generated_text[len(prompt):]
        return completion

    # 加载所有 HumanEval 问题
    print("加载测试问题...")
    all_problems = read_problems()
    total_problems = len(all_problems)
    
    print(f"总共 {total_problems} 个测试问题")
    
    # 测试所有问题
    samples = []
    print("\n开始代码生成测试...")
    
    for i, (task_id, problem) in enumerate(all_problems.items()):
        prompt = problem["prompt"]
        
        if (i + 1) % 10 == 0:
            print(f"进度: {i+1}/{total_problems} ({((i+1)/total_problems)*100:.1f}%)")
        
        try:
            completion = generate_code(prompt)
            samples.append({
                "task_id": task_id,
                "completion": completion,
                "prompt": prompt
            })
        except Exception as e:
            print(f"问题 {task_id} 生成失败: {e}")
            samples.append({
                "task_id": task_id,
                "completion": "# Generation failed due to error",
                "prompt": prompt
            })

    # 评估结果
    print("\n正在评估测试结果...")
    try:
        results = evaluate_functional_correctness(
            "full_humaneval_results.json",
            samples,
            problem_file=None,
            k=[1]  # 计算 Pass@1
        )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n=== 完整测试结果 ===")
        print(f"测试问题总数: {len(samples)}")
        print(f"Pass@1: {results.get('pass@1', 'N/A')}")
        print(f"总测试时间: {total_time/60:.2f} 分钟")
        
        # 保存详细结果
        result_summary = {
            "model": model_path,
            "pass_at_1": results.get('pass@1', 'N/A'),
            "total_problems": len(samples),
            "test_time_minutes": total_time/60,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open("full_test_summary.json", "w") as f:
            json.dump(result_summary, f, indent=2)
            
        with open("full_test_detailed_results.txt", "w") as f:
            f.write(f"HumanEval 完整测试结果\n")
            f.write(f"模型: {model_path}\n")
            f.write(f"测试时间: {result_summary['timestamp']}\n")
            f.write(f"总问题数: {result_summary['total_problems']}\n")
            f.write(f"Pass@1: {result_summary['pass_at_1']}\n")
            f.write(f"测试耗时: {result_summary['test_time_minutes']:.2f} 分钟\n\n")
            f.write("="*80 + "\n\n")
            
            for i, sample in enumerate(samples):
                f.write(f"问题 {i+1}: {sample['task_id']}\n")
                f.write(f"Prompt:\n{sample['prompt']}\n")
                f.write(f"生成代码:\n{sample['completion']}\n")
                f.write("-" * 80 + "\n\n")
        
        print("✓ 详细结果已保存:")
        print("  - full_test_summary.json (摘要)")
        print("  - full_test_detailed_results.txt (详细代码生成)")
        
    except Exception as e:
        print(f"评估过程中出错: {e}")

if __name__ == "__main__":
    main()
