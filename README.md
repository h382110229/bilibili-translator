# B站视频AI转译系统

## 项目概述
为 MSP 运维管理者构建的 B站视频内容提取和 AI 转译系统。支持 B站 URL 直接输入，自动下载并转译，输出结构化 Markdown 到 Obsidian 知识库。

**核心能力：自动下载 → Whisper ASR 语音转写 → OCR 视频帧文字识别 → LLM 结构化整理 → Obsidian 归档**

## 架构

```
输入: B站 URL / 本地视频文件
  ↓
[1] 视频下载 (B站API / yt-dlp)
  ↓
[2] 音频提取 (FFmpeg)
  ↓
[3] ASR 语音转写 (whisper-cli / Groq Whisper API)
  ↓
[4] OCR 视频帧文字识别 (PaddleOCR 本地 / 百度OCR / OCR.space)
  ↓
[5] LLM 结构化整理 (LongCat API)
  ↓
[6] 归档到 Obsidian 知识库 (含自动 wikilink)
  ↓
输出: Markdown / SRT / JSON
```

## 技术栈

| 组件 | 方案 | 说明 |
|------|------|------|
| **ASR** | whisper-cli (whisper.cpp C++) | 本地推理，零 Python 依赖 |
| **云端 ASR** | Groq Whisper API | 备选，速度快，免费额度 7200秒/小时 |
| **音频处理** | FFmpeg | 视频→音频提取、格式转换 |
| **OCR (本地)** | PaddleOCR 3.x + PP-OCRv5 | 视频帧文字识别 |
| **OCR (云端)** | 百度OCR PPOCR-v5 / OCR.space | 备选，百度中文更强 |
| **LLM** | LongCat API (OpenAI 兼容) | ASR 文本结构化整理 |
| **下载** | B站API + yt-dlp | B站专用API绕过412反爬 |
| **Web UI** | Flask | 任务队列 + 实时日志 |
| **语言** | Python 3.10+ | Pipeline 编排 |

## 快速开始

### 1. 环境准备

```bash
# 系统依赖
brew install whisper-cpp    # 或从 whisper.cpp 编译
brew install ffmpeg

# Python 环境
python3.10 -m venv venv310
source venv310/bin/activate
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env 填入 API Key（可选，不填则使用本地引擎）
```

### 3. 转译视频

```bash
# 转译 B站视频（自动下载）
python3 pipeline.py --url "https://www.bilibili.com/video/BVxxxx"

# 转译本地视频
python3 pipeline.py --video /path/to/video.mp4

# 使用云端 ASR（需要 GROQ_API_KEY）
python3 pipeline.py --url "https://www.bilibili.com/video/BVxxxx" --asr-provider cloud

# 一键归档到 Obsidian
python3 auto_archive.py --url "https://www.bilibili.com/video/BVxxxx"

# 启动 Web UI
python3 web_ui.py  # 访问 http://localhost:18080
```

## 命令行参数

### pipeline.py

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--url` | — | 视频URL（B站/YouTube等） |
| `--video` | — | 本地视频文件路径 |
| `--output` | output | 输出目录 |
| `--language` | zh | 语言代码 |
| `--asr-provider` | local | ASR引擎: local / cloud |
| `--groq-api-key` | — | Groq API Key（也可设环境变量） |
| `--ocr-provider` | local | OCR引擎: local / cloud |
| `--no-ocr` | false | 跳过OCR |
| `--keep-video` | false | 保留下载的视频文件 |

### auto_archive.py

| 参数 | 说明 |
|------|------|
| `--url` | B站视频URL |
| `--no-ocr` | 跳过OCR |
| `--no-llm` | 跳过LLM结构化 |
| `--no-filter` | 跳过内容过滤 |
| `--keep-video` | 保留视频文件 |
| `--force-reprocess` | 强制重新处理（忽略缓存） |

## 项目结构

```
bilibili-translator/
├── pipeline.py              # 主入口：视频 → 字幕完整流程
├── auto_archive.py          # 一键归档到 Obsidian
├── web_ui.py                # Web UI (Flask)
├── compare_quality.py       # 转译质量对比工具
├── src/
│   ├── audio_processor.py   # FFmpeg 音频提取/分段
│   ├── transcribe.py        # whisper-cli 封装/解析/输出
│   ├── asr_cloud.py         # Groq Whisper API 封装
│   ├── video_frame_extractor.py  # FFmpeg 视频帧提取（含去重）
│   ├── ocr_processor.py     # PaddleOCR 封装/批量识别/ASR 合并
│   ├── ocr_cloud.py         # 百度OCR + OCR.space 双引擎
│   ├── llm_summarizer.py    # LLM 结构化整理
│   ├── bilibili_downloader.py  # B站视频下载 + yt-dlp
│   └── content_filter.py    # 敏感词过滤
├── models/                  # whisper 模型（gitignore）
├── output/                  # 输出目录（gitignore）
├── docs/                    # 开发文档
├── requirements.txt         # Python 依赖
├── .env.example             # 环境变量模板
└── .gitignore
```

## 输出文件

| 文件 | 说明 |
|------|------|
| `*_transcription.md` | ASR 转写结果（时间戳+文本） |
| `*_ocr.md` | OCR 识别结果（逐帧） |
| `*_merged.md` | ASR + OCR 合并字幕 |
| `*.srt` | SRT 字幕文件 |
| `*.json` | 结构化 JSON 数据 |
| `*_structured.md` | LLM 结构化 Markdown |

## 缓存与断点续传

- 中间结果保存在 `output/.cache/` 目录
- 支持断点续传：中断后重新运行自动跳过已完成步骤
- `--force-reprocess` 强制重新处理

## 配置说明

所有 API Key 通过环境变量或 `.env` 文件配置，**不硬编码**：

| 环境变量 | 说明 | 获取地址 |
|----------|------|----------|
| `GROQ_API_KEY` | Groq Whisper API | https://console.groq.com |
| `BAIDU_OCR_API_KEY` | 百度OCR API Key | https://cloud.baidu.com |
| `BAIDU_OCR_SECRET_KEY` | 百度OCR Secret Key | https://cloud.baidu.com |
| `OCRSPACE_API_KEY` | OCR.space API Key | https://ocr.space/ocrapi |
| `LONGCAT_API_KEY` | LongCat API Key | https://longcat.chat |
| `OBSIDIAN_VAULT` | Obsidian 知识库路径 | 默认 `~/Github/HawkNote` |

## 开发文档

- `docs/B站视频AI转译MVP.md` - MVP 开发记录
- `docs/模型升级指南.md` - 模型升级路径
- `docs/下载状态.md` - 下载模块状态

## 技术踩坑

1. **B站412反爬**：yt-dlp 直接下载B站视频会触发412，需使用B站API获取流URL后下载
2. **PaddleOCR多线程崩溃**：C++层非线程安全，必须串行（max_workers=1）
3. **Groq Whisper限流**：7200秒音频/小时，长音频需分段处理
4. **llvmlite/LLVM兼容性**：llvmlite 0.47需LLVM 21，Homebrew提供22不兼容，故选用 whisper-cli 方案

## License

MIT
