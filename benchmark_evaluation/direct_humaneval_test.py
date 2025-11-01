import os
import sys
import torch
import json
import time
import tempfile
from transformers import AutoModelForCausalLM, AutoTokenizer

# 添加 human-eval 到 Python 路径
sys.path.insert(0, '/root/autodl-tmp/human-eval')

try:
    from human_eval.data import read_problems, write_jsonl
    from human_eval.evaluation import evaluate_functional_correctness
    print("✓ 成功导入 HumanEval 模块")
    HAS_HUMANEVAL = True
except ImportError as e:
    print(f"导入失败: {e}")
    print("请确保已克隆 human-eval 仓库到 /root/autodl-tmp/human-eval")
    HAS_HUMANEVAL = False
    sys.exit(1)

def main():
    print("=== HumanEval 直接测试开始 ===\n")
    start_time = time.time()
    
    # 模型路径
    model_path = "/root/autodl-tmp/llama3-8b-instruct"
    print(f"模型路径: {model_path}")
    
    # 加载模型
    print("正在加载模型...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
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
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        completion = generated_text[len(prompt):]
        return completion

    # 加载所有问题
    print("加载 HumanEval 问题集...")
    problems = read_problems()
    total_problems = len(problems)
    
    print(f"总共 {total_problems} 个测试问题")
    
    # 为了快速测试，只测试前20个问题
    test_problems = dict(list(problems.items())[:20])
    
    samples = []
    print(f"\n开始测试 {len(test_problems)} 个问题...")
    
    for i, (task_id, problem) in enumerate(test_problems.items()):
        prompt = problem["prompt"]
        
        if (i + 1) % 5 == 0:
            print(f"进度: {i+1}/{len(test_problems)}")
        
        try:
            completion = generate_code(prompt)
            samples.append({
                "task_id": task_id,
                "completion": completion
            })
        except Exception as e:
            print(f"问题 {task_id} 生成失败: {e}")
            samples.append({
                "task_id": task_id,
                "completion": "# Generation failed"
            })

    # 评估结果
    print("\n正在评估测试结果...")
    
    # 创建临时文件用于评估
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        write_jsonl(f.name, samples)
        temp_file = f.name
    
    try:
        results = evaluate_functional_correctness(
            temp_file,
            k=[1]
        )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n=== 测试结果 ===")
        print(f"测试问题数量: {len(samples)}")
        print(f"Pass@1: {results['pass@1']}")
        print(f"测试时间: {total_time/60:.2f} 分钟")
        
        # 保存结果
        result_summary = {
            "model": model_path,
            "pass_at_1": results['pass@1'],
            "tested_problems": len(samples),
            "total_time_minutes": total_time/60,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open("direct_test_results.json", "w") as f:
            json.dump(result_summary, f, indent=2)
            
        # 保存详细生成结果
        with open("direct_detailed_results.txt", "w") as f:
            f.write(f"HumanEval 测试结果 (前{len(samples)}题)\n")
            f.write(f"Pass@1: {results['pass@1']}\n\n")
            
            for i, sample in enumerate(samples):
                problem = problems[sample['task_id']]
                f.write(f"问题 {i+1}: {sample['task_id']}\n")
                f.write(f"Prompt:\n{problem['prompt']}\n")
                f.write(f"生成代码:\n{sample['completion']}\n")
                f.write("-" * 80 + "\n\n")
        
        print("✓ 结果已保存:")
        print("  - direct_test_results.json")
        print("  - direct_detailed_results.txt")
        
    except Exception as e:
        print(f"评估失败: {e}")
    finally:
        # 清理临时文件
        if os.path.exists(temp_file):
            os.unlink(temp_file)

if __name__ == "__main__":
    main()
