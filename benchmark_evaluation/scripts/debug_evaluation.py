import os
import sys
import json
import tempfile
import traceback
from human_eval.data import read_problems, write_jsonl
from human_eval.evaluation import evaluate_functional_correctness

# 设置环境
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, '/root/autodl-tmp/human-eval')

def debug_evaluation():
    print("=== HumanEval 标准评估调试 ===")
    
    # 1. 检查环境
    print("\n1. 检查 Python 环境...")
    print(f"Python版本: {sys.version}")
    print(f"工作目录: {os.getcwd()}")
    
    # 2. 检查 HumanEval 安装
    print("\n2. 检查 HumanEval 安装...")
    try:
        problems = read_problems()
        print(f"✓ 成功加载 {len(problems)} 个问题")
    except Exception as e:
        print(f"✗ 加载问题失败: {e}")
        return
    
    # 3. 加载之前生成的样本
    print("\n3. 加载生成的代码样本...")
    try:
        with open('/root/autodl-tmp/full_debug_samples.json', 'r') as f:
            samples = json.load(f)
        print(f"✓ 加载了 {len(samples)} 个样本")
    except Exception as e:
        print(f"✗ 加载样本失败: {e}")
        return
    
    # 4. 分析前几个样本
    print("\n4. 分析样本质量...")
    for i, sample in enumerate(samples[:3]):
        print(f"\n样本 {i+1}: {sample['task_id']}")
        print(f"生成代码长度: {len(sample['completion'])} 字符")
        print(f"代码预览: {sample['completion'][:200]}...")
        
        # 检查常见问题
        issues = []
        if sample['completion'].startswith("# Generation failed"):
            issues.append("生成失败")
        if "```" in sample['completion']:
            issues.append("包含代码块标记")
        if sample['completion'].count('\n') < 2:
            issues.append("代码行数太少")
        if not any(keyword in sample['completion'] for keyword in ['return', 'def ', 'print', '=']):
            issues.append("缺少关键代码结构")
        
        if issues:
            print(f"⚠ 潜在问题: {', '.join(issues)}")
        else:
            print("✓ 代码结构看起来正常")
    
    # 5. 尝试单个问题评估
    print("\n5. 尝试单个问题评估...")
    single_sample = [samples[0]]  # 只测试第一个样本
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        write_jsonl(f.name, single_sample)
        temp_file = f.name
    
    try:
        print(f"评估单个问题: {single_sample[0]['task_id']}")
        results = evaluate_functional_correctness(temp_file, k=[1])
        print(f"✓ 单个问题评估成功: {results}")
    except Exception as e:
        print(f"✗ 单个问题评估失败: {e}")
        print("详细错误信息:")
        traceback.print_exc()
    
    # 6. 尝试小批量评估
    print("\n6. 尝试小批量评估 (3个问题)...")
    small_batch = samples[:3]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        write_jsonl(f.name, small_batch)
        temp_file2 = f.name
    
    try:
        print(f"评估 {len(small_batch)} 个问题...")
        results = evaluate_functional_correctness(temp_file2, k=[1])
        print(f"✓ 小批量评估成功: {results}")
    except Exception as e:
        print(f"✗ 小批量评估失败: {e}")
    
    # 7. 检查执行环境
    print("\n7. 检查执行环境...")
    try:
        # 创建一个简单的测试函数来检查执行环境
        test_code = """
def test_function():
    return 42
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(test_code)
            test_file = f.name
        
        # 尝试导入和执行
        import importlib.util
        spec = importlib.util.spec_from_file_location("test_module", test_file)
        test_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(test_module)
        result = test_module.test_function()
        print(f"✓ 基本代码执行测试通过: {result}")
        
        # 清理
        os.unlink(test_file)
        
    except Exception as e:
        print(f"✗ 基本执行环境检查失败: {e}")
    
    # 8. 生成详细的错误报告
    print("\n8. 生成调试报告...")
    debug_report = {
        "python_version": sys.version,
        "working_directory": os.getcwd(),
        "samples_loaded": len(samples),
        "human_eval_path": '/root/autodl-tmp/human-eval',
        "environment_check": "completed"
    }
    
    with open('/root/autodl-tmp/debug_report.json', 'w') as f:
        json.dump(debug_report, f, indent=2)
    
    print("✓ 调试报告已保存到: /root/autodl-tmp/debug_report.json")
    print("\n=== 调试完成 ===")

if __name__ == "__main__":
    debug_evaluation()
