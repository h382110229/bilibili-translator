# B站视频AI转译系统

基于云端 ASR + 本地 LLM 的 B 站视频内容提取与翻译系统。

## 架构

```
B站视频 URL
    │
    ▼
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│ 视频下载     │───▶│ ASR 语音识别  │───▶│ CC字幕合并   │
│ (yt-dlp)    │    │ (Gemini)     │    │              │
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                                              ▼
                   ┌──────────────┐    ┌──────────────┐
                   │ LLM 总结     │◀───│ 中文翻译      │
                   │ (MiMo)      │    │ (Gemma 4 E4B) │
                   └──────────────┘    └──────────────┘
                          │
                          ▼
                   Markdown 笔记输出
```

## 技术栈

| 组件 | 方案 | 说明 |
|------|------|------|
| **ASR** | Gemini 3.1 Flash Lite | 云端 API，国内直连，免费 500 RPD |
| **ASR (备选)** | Gemini via Cloudflare Worker | 需要时切换 `--use-worker` |
| **CC字幕** | B站 API 直接获取 | 优先使用原始字幕 |
| **OCR** | 百度 PaddleOCR v5 | 云端 API，免费 |
| **翻译** | Gemma 4 E4B (本地) | Intel Arc A580 GPU，~28 t/s |
| **LLM总结** | MiMo v2.5 (云端) | 生成结构化笔记 |
| **下载** | yt-dlp / B站 API | 支持多分P视频 |

## 环境要求

- Python 3.12+
- FFmpeg
- Gemini API Key（免费申请：https://aistudio.google.com/apikey）
- 本地翻译需要 Gemma 4 E4B 模型（可选）

## 快速开始

```bash
cd bilibili-translator

# 设置环境变量
export GEMINI_API_KEY="your_gemini_api_key"

# 转译 B 站视频（ASR only）
python3 pipeline.py --url "https://www.bilibili.com/video/BVxxxx" --asr-provider gemini --no-ocr --no-llm

# 完整流程（ASR + OCR + 翻译 + 总结）
python3 pipeline.py --url "https://www.bilibili.com/video/BVxxxx" --asr-provider gemini

# 转译本地视频
python3 pipeline.py --video /path/to/video.mp4 --asr-provider gemini --language zh
```

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--url` | — | B站视频 URL（与 --video 二选一） |
| `--video` | — | 本地视频文件路径 |
| `--asr-provider` | `gemini` | ASR 提供商 (`gemini` / `groq` / `whisper`) |
| `--language` | `zh` | 语言代码 |
| `--output` | `output` | 输出目录 |
| `--no-ocr` | false | 跳过 OCR 步骤 |
| `--no-llm` | false | 跳过 LLM 总结 |
| `--use-worker` | false | 通过 Cloudflare Worker 中转 Gemini API |
| `--quality` | 32 | B站视频画质 (16=360P, 32=480P, 64=720P) |

## 环境变量

| 变量 | 说明 |
|------|------|
| `GEMINI_API_KEY` | Gemini API Key（必需） |
| `HAWK_WORKER_TOKEN` | Cloudflare Worker 鉴权 Token（可选，仅 Worker 模式） |
| `GROQ_API_KEY` | Groq API Key（可选，groq ASR 模式） |
| `BAIDU_API_KEY` | 百度 OCR API Key（可选） |
| `BAIDU_SECRET_KEY` | 百度 OCR Secret Key（可选） |

## 项目结构

```
bilibili-translator/
├── pipeline.py              # 主入口
├── src/
│   ├── asr_gemini.py        # Gemini ASR (直连 / Worker)
│   ├── asr_cloud.py         # Groq ASR (备选)
│   ├── audio_processor.py   # FFmpeg 音频处理
│   ├── bilibili_downloader.py  # B站视频下载
│   ├── video_frame_extractor.py # 视频帧提取
│   ├── ocr_processor.py     # PaddleOCR (本地)
│   ├── ocr_cloud.py         # 百度 OCR (云端)
│   ├── translator_local.py  # 本地 Gemma 翻译
│   ├── llm_summarizer.py    # LLM 总结 (MiMo)
│   └── content_filter.py    # 敏感词过滤
├── start_gemma_server.sh    # Gemma 服务启停脚本
├── output/                  # 输出目录
├── downloads/               # 下载缓存
├── requirements.txt
├── .env.example             # 环境变量模板
└── .gitignore
```

## 开发日志

### Phase 1: 本地 ASR (whisper-cli)
- Day 1-4: 项目搭建、whisper-cli ASR、PaddleOCR、B站下载集成

### Phase 2: 云端 ASR + 翻译
- Day 5-7: Groq Whisper ASR、百度 OCR、Gemma 4 E4B 本地翻译
- Groq 长音频分段：>15MB 自动按 10min 分段

### Phase 3: Gemini ASR + CC字幕
- Gemini 3.1 Flash Lite ASR：国内直连，免费 500 RPD
- B站 CC 字幕自动提取，与 ASR 结果合并
- MiMo v2.5 LLM 总结
- Cloudflare Worker 中转（备用方案）

## 参考

- Gemini API: https://ai.google.dev/gemini-api/docs
- B站视频下载: https://github.com/yt-dlp/yt-dlp
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- Gemma: https://ai.google.dev/gemma
