#!/usr/bin/env python3
"""
测试 LLM 结构化模块
使用已有的 ASR 转写文本，测试 LLM 整理效果
"""

import os
import sys

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from llm_summarizer import LLMSummarizer, load_api_key_from_hermes_config

# 从 Hermes 配置读取 API Key
api_key = load_api_key_from_hermes_config()
if not api_key:
    print("❌ 未找到 LongCat API Key。请检查 ~/.hermes/config.yaml")
    sys.exit(1)

print(f"✅ API Key 已加载: {api_key[:10]}...")

# 读取已有的 ASR 转写文本
raw_text_path = os.path.join(os.path.dirname(__file__), "output", "day5_hermes_test", "compare_analysis.py")

# 从 compare_analysis.py 中提取 asr_text
# 直接读取纯文本文件
raw_text_file = os.path.join(os.path.dirname(__file__), "output", "day5_hermes_test", "BV1zGD9BrEwe_raw.txt")

# 如果没有纯文本文件，从 compare_analysis.py 中提取
if not os.path.exists(raw_text_file):
    print("从 compare_analysis.py 提取 ASR 文本...")
    with open(raw_text_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 提取 asr_text 变量的内容
    start = content.find('asr_text = """')
    if start == -1:
        print("❌ 未找到 asr_text")
        sys.exit(1)

    start = content.find('"""', start) + 3
    end = content.find('"""', start)
    raw_text = content[start:end].strip()

    # 保存为纯文本
    os.makedirs(os.path.dirname(raw_text_file), exist_ok=True)
    with open(raw_text_file, "w", encoding="utf-8") as f:
        f.write(raw_text)
    print(f"✅ ASR 文本已提取: {len(raw_text)} 字")
else:
    with open(raw_text_file, "r", encoding="utf-8") as f:
        raw_text = f.read()
    print(f"✅ 读取已有 ASR 文本: {len(raw_text)} 字")

# 初始化 LLM
summarizer = LLMSummarizer(api_key=api_key)

# 视频信息
video_info = {
    "title": "🚀Hermes Agent高级玩法！微信扫码即用+LLM Wiki知识库+Obsidian图谱，AI知识管理终极方案！",
    "uploader": "霍克",
    "duration": 907,  # 15分07秒
    "webpage_url": "https://www.bilibili.com/video/BV1zGD9BrEwe",
}

# 调用 LLM 整理
print("\n--- 开始 LLM 结构化整理 ---\n")
structured_text = summarizer.structure_transcription(
    raw_text=raw_text,
    video_title=video_info["title"],
    video_info=video_info,
)

# 保存结果
output_dir = os.path.join(os.path.dirname(__file__), "output", "day5_hermes_test")
output_path = os.path.join(output_dir, "BV1zGD9BrEwe_structured.md")
summarizer.save_structured_markdown(
    structured_text=structured_text,
    output_path=output_path,
    raw_text=None,  # 不追加原始文本，保持整洁
)

print(f"\n✅ 结构化 Markdown 已保存: {output_path}")
print(f"   原始文本: {len(raw_text)} 字")
print(f"   结构化后: {len(structured_text)} 字")
print(f"   压缩比: {len(structured_text)/len(raw_text)*100:.0f}%")

# 同时输出到终端预览
print("\n" + "=" * 60)
print("📄 结构化 Markdown 预览（前 2000 字）")
print("=" * 60)
print(structured_text[:2000])
if len(structured_text) > 2000:
    print(f"\n... (共 {len(structured_text)} 字，完整内容见文件)")
