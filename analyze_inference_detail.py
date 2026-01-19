import sys
sys.path.append('.')
with open('inference.py', 'r') as f:
    content = f.read()

print("=== inference.py 详细分析 ===")
print("=" * 60)

# 分析主要函数
import re

# 查找所有函数
functions = re.findall(r'def (\w+\([^)]*\))', content)
print("📋 函数列表:")
for i, func in enumerate(functions, 1):
    print(f"  {i:2d}. {func}")

print("\n" + "=" * 60)
print("🔍 主函数 main() 详细流程:")

# 提取main函数内容
main_pattern = r'def main\([^)]*\):(.*?)(?=\ndef|\Z)'
main_match = re.search(main_pattern, content, re.DOTALL)

if main_match:
    main_content = main_match.group(1)
    lines = [line.rstrip() for line in main_content.split('\n')]
    
    # 分析关键步骤
    steps = []
    current_step = None
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        
        # 识别关键操作
        if 'CatVTONPipeline' in line:
            current_step = "模型初始化"
            steps.append((current_step, line))
        elif 'DataLoader' in line:
            current_step = "数据加载"
            steps.append((current_step, line))
        elif 'for.*in.*dataloader' in line or 'enumerate(dataloader)' in line:
            current_step = "推理循环"
            steps.append((current_step, line))
        elif 'save' in line.lower() or 'Image.save' in line:
            current_step = "结果保存"
            steps.append((current_step, line))
        elif current_step and ('process' in line or 'generate' in line or 'inference' in line):
            steps.append((current_step + " - 处理", line))
    
    # 打印步骤
    print("主要处理流程:")
    for i, (step, code) in enumerate(steps[:20], 1):
        print(f"  {i:2d}. [{step}]")
        if len(code) > 100:
            print(f"      {code[:100]}...")
        else:
            print(f"      {code}")

print("\n" + "=" * 60)
print("📊 数据流分析:")

# 查找数据相关代码
data_keywords = ['test_pairs', 'image', 'cloth', 'agnostic', 'mask', 'dataloader']
print("数据相关代码行:")
for i, line in enumerate(content.split('\n'), 1):
    if any(keyword in line.lower() for keyword in data_keywords):
        if len(line.strip()) > 10:  # 忽略空行或很短的行
            print(f"  第{i:4d}行: {line.strip()[:80]}")

print("\n" + "=" * 60)
print("✅ 分析完成！")
print("下一步：基于此流程开发视频处理脚本")
