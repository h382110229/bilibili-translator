# B站视频AI转译系统 - 开发进度

## 项目状态: 🟢 核心功能完成 (95%)

最后更新: 2026-04-26

## 已完成功能

### Day 1-2: 基础架构 ✅
- [x] B站视频下载 (yt-dlp)
- [x] 音频提取 (FFmpeg)
- [x] Whisper ASR 转写 (whisper-cli, C++ 无 Python ML 依赖)
- [x] 基础 CLI 界面

### Day 3-5: LLM 结构化 + Obsidian 归档 ✅
- [x] LLM 结构化整理 (LongCat API)
- [x] 视频标题命名 (sanitize_filename)
- [x] Obsidian frontmatter 自动生成
- [x] Wikilink 自动匹配 (115页面索引)
- [x] Git 自动提交

### Day 6: OCR + 断点续传 + 批量处理 ✅
- [x] PaddleOCR 视频帧文字识别 (Step 3.5)
- [x] 断点续传缓存机制 (.cache/ 目录)
- [x] 批量处理模式 (--batch-file)
- [x] --force-reprocess 缓存绕过

### Day 7: 内容过滤 + Web UI ✅
- [x] 敏感词过滤模块 (content_filter.py)
  - 内置词库 (广告营销/色情暴力/政治敏感)
  - 自定义词库 (--filter-file)
  - 命中统计报告
- [x] --model auto 自动选择最佳 whisper 模型
- [x] 模型升级指南 (docs/模型升级指南.md)
- [x] Flask Web UI 原型 (web_ui.py)
  - 单视频/批量转译
  - 实时任务队列
  - 历史记录浏览
  - 深色主题响应式布局
- [x] pip install Flask 到 venv310

## 待完成 (5%)

- [ ] Whisper medium 模型下载 (~1.4GB, 需手动下载)
- [ ] Web UI 部署到生产环境 (nginx + gunicorn)
- [ ] 飞书/企业微信通知集成
- [ ] 敏感词库持续更新

## 技术栈

| 组件 | 方案 | 备注 |
|------|------|------|
| 视频下载 | yt-dlp | 支持B站/YouTube等 |
| ASR | whisper-cli (C++) | 无 PyTorch/numba/llvmlite |
| OCR | PaddleOCR 3.5 | 中文识别优秀 |
| LLM | LongCat API | 结构化整理 |
| 知识库 | Obsidian + Git | 自动归档+版本控制 |
| Web UI | Flask | 轻量级, 端口18080 |
| 过滤 | 自研 content_filter | 正则+词库 |

## 快速启动

```bash
# 激活环境
cd ~/Github/HawkNote/bilibili-translator
source venv310/bin/activate

# 单视频
python3 auto_archive.py --url https://www.bilibili.com/video/BVxxx

# 批量
python3 auto_archive.py --batch-file urls.txt

# Web UI
python3 web_ui.py
# 访问 http://localhost:18080

# 下载 medium 模型 (可选, 提升中文准确率)
cd models
wget https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin
```

## 项目结构

```
bilibili-translator/
├── auto_archive.py          # 主流程 (875行)
├── web_ui.py                # Flask Web UI
├── src/
│   ├── bilibili_downloader.py
│   ├── audio_processor.py
│   ├── transcribe.py
│   ├── llm_summarizer.py
│   ├── video_frame_extractor.py
│   ├── ocr_processor.py
│   └── content_filter.py     # Day 7 新增
├── docs/
│   └── 模型升级指南.md       # Day 7 新增
├── models/
│   └── ggml-base.bin         # 当前模型
├── .cache/                   # 断点续传缓存
└── output/                   # 临时输出
```
