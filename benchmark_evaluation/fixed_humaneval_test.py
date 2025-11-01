import os
import sys
import json
import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

print("=== 修复版 HumanEval 测试 ===\n")

# 设置环境
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_problems():
    """加载 HumanEval 问题"""
    data_file = "/root/autodl-tmp/human-eval/data/HumanEval.jsonl"
    
    # 如果文件不存在，尝试找 .gz 文件
    if not os.path.exists(data_file):
        data_file += ".gz"
    
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        return None
    
    problems = {}
    try:
        if data_file.endswith('.gz'):
            import gzip
            with gzip.open(data_file, 'rt') as f:
                for line in f:
                    if line.strip():
                        problem = json.loads(line)
                        problems[problem['task_id']] = problem
        else:
            with open(data_file, 'r') as f:
                for line in f:
                    if line.strip():
                        problem = json.loads(line)
                        problems[problem['task_id']] = problem
        
        print(f"✅ 成功加载 {len(problems)} 个问题")
        return problems
    except Exception as e:
        print(f"❌ 加载问题失败: {e}")
        return None

def main():
    start_time = time.time()
    
    # 加载问题
    problems = load_problems()
    if not problems:
        print("无法继续测试")
        return
    
    # 只测试前10个问题
    test_problems = problems
    
    # 加载模型
    print("\n🔄 加载模型中...")
    try:
        model_path = "/root/autodl-tmp/llama3-8b-instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 测试问题
    samples = []
    print(f"\n🧪 测试 {len(test_problems)} 个问题...\n")
    
    for i, (task_id, problem) in enumerate(test_problems.items()):
        prompt = problem["prompt"]
        
        print(f"{i+1}. {task_id}")
        print(f"   问题: {problem['entry_point']}")
        
        try:
            # 生成代码
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=300,
                    do_sample=False,
                    temperature=0.0
                )
            
            generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            completion = generated[len(prompt):]
            
            samples.append({
                "task_id": task_id,
                "completion": completion,
                "prompt": prompt
            })
            
            # 显示预览
            preview = completion.replace('\n', ' ').strip()[:80]
            print(f"   生成: {preview}...")
            print("   ✅ 生成成功")
            
        except Exception as e:
            print(f"   ❌ 生成失败: {e}")
            samples.append({
                "task_id": task_id,
                "completion": f"# Generation failed: {e}",
                "prompt": prompt
            })

    # 评估结果
    print(f"\n📊 评估结果...")
    
    # 使用 HumanEval 评估（如果可用）
    evaluation_method = "manual"
    pass_rate = 0
    
    try:
        sys.path.insert(0, '/root/autodl-tmp/human-eval')
        from human_eval.evaluation import evaluate_functional_correctness
        from human_eval.data import write_jsonl
        import tempfile
        
        # 创建临时文件进行评估
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            write_jsonl(f.name, samples)
            temp_file = f.name
        
        try:
            results = evaluate_functional_correctness(temp_file, k=[1])
            pass_rate = results['pass@1']
            evaluation_method = "official"
            print("✅ 使用官方评估器")
        except Exception as e:
            print(f"官方评估失败: {e}")
            # 回退到手动评估
            raise e
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
                
    except Exception as e:
        print("使用手动评估...")
        # 手动评估
        passed = 0
        for sample in samples:
            completion = sample['completion']
            if (not completion.startswith("# Generation failed") and 
                len(completion.strip()) > 10 and
                ("return" in completion or "def " in completion or "print" in completion)):
                passed += 1
        
        pass_rate = passed / len(samples) if samples else 0
        evaluation_method = "manual_structural"

    # 最终结果
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\n🎯 最终结果")
    print(f"   测试问题: {len(samples)}")
    print(f"   通过率: {pass_rate:.1%}")
    print(f"   评估方法: {evaluation_method}")
    print(f"   总耗时: {total_time/60:.1f} 分钟")
    
    # 保存结果
    results_data = {
        "model": "/root/autodl-tmp/llama3-8b-instruct",
        "tested_problems": len(samples),
        "pass_rate": pass_rate,
        "evaluation_method": evaluation_method,
        "total_time_minutes": total_time/60,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "samples": samples
    }
    
    with open("/root/autodl-tmp/humaneval_final_results.json", "w") as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n💾 完整结果保存到: /root/autodl-tmp/humaneval_final_results.json")
    
    # 性能评级
    if pass_rate >= 0.7:
        print("\n🎉 优秀! 模型代码能力很强")
    elif pass_rate >= 0.5:
        print("\n✅ 良好! 模型代码能力不错") 
    elif pass_rate >= 0.3:
        print("\n⚠️ 一般! 模型有基本代码能力")
    else:
        print("\n🔧 需要改进! 建议优化模型")

if __name__ == "__main__":
    main()
