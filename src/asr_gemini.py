"""
ASR 云端模块 — Gemini 3.1 Flash Lite

支持两种模式:
  1. 直连: 直接调用 Gemini API (国内直连, 无需代理)
  2. Worker: 通过 Cloudflare Worker 中转 (备用)

特点:
  - 免费: 500 RPD (每日请求上限)
  - 支持音频: 最长 8.4 小时
  - 中文识别质量好
"""

import os
import json
import base64
import tempfile
from pathlib import Path
from typing import Optional
import urllib.request
import urllib.error


class GeminiASR:
    """基于 Gemini 3.1 Flash Lite 的云端语音转文字"""

    # Gemini 直连 API
    GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    DEFAULT_API_KEY = os.environ.get("GEMINI_API_KEY", "")

    # Worker 中转地址 (备用)
    WORKER_URL = "https://hawk-ai-proxy.hawkren.online"
    APP_TOKEN = os.environ.get("HAWK_WORKER_TOKEN", "")

    # 模型名
    MODELS = {
        "3.1-flash-lite": "gemini-3.1-flash-lite-preview",
        "3-flash": "gemini-3-flash-preview",
    }

    def __init__(
        self,
        api_key: str = "",
        model: str = "3.1-flash-lite",
        language: str = "zh",
        use_worker: bool = False,
        worker_url: str = "",
        app_token: str = "",
    ):
        self.model = self.MODELS.get(model, model)
        self.language = language
        self.api_key = api_key or self.DEFAULT_API_KEY
        self.use_worker = use_worker
        self.worker_url = (worker_url or self.WORKER_URL).rstrip("/")
        self.app_token = app_token or self.APP_TOKEN

        mode = "Worker Proxy" if use_worker else "直连"
        print(f"[GeminiASR] 初始化完成 (model={self.model}, mode={mode})")

    def transcribe(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        lang = language or self.language

        # WAV 太大则压缩为 MP3
        file_size_mb = audio_path.stat().st_size / 1024 / 1024
        if str(audio_path).endswith(".wav") or file_size_mb > 10:
            print(f"[GeminiASR] 音频 {file_size_mb:.1f}MB，压缩为 MP3...")
            audio_path = Path(self._compress_audio(str(audio_path)))

        # 读取音频并 base64 编码
        actual_size = audio_path.stat().st_size / 1024 / 1024
        print(f"[GeminiASR] 读取音频: {audio_path.name} ({actual_size:.1f}MB)")
        audio_data = base64.b64encode(audio_path.read_bytes()).decode("utf-8")

        # MIME 类型
        mime_map = {
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
            ".m4a": "audio/mp4",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".webm": "audio/webm",
        }
        mime_type = mime_map.get(audio_path.suffix.lower(), "audio/mpeg")

        lang_name = {"zh": "中文", "en": "English", "ja": "Japanese"}.get(lang, lang)
        prompt = f"请将这段音频转录为文字。语言：{lang_name}。输出格式要求：每一段文字前标注时间戳，格式为 [MM:SS]，段落之间换行。"

        # 调用 API
        if self.use_worker:
            print(f"[GeminiASR] 调用 Gemini API 转录中 (via Worker Proxy)...")
            result = self._call_worker(audio_data, mime_type, prompt)
        else:
            print(f"[GeminiASR] 调用 Gemini API 转录中 (直连)...")
            result = self._call_direct(audio_data, mime_type, prompt)

        # 解析结果
        segments = self._parse_segments(result)
        full_text = "\n".join(s["text"] for s in segments)

        # 输出 Markdown
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"# ASR 转译结果 (Gemini {self.model})\n\n")
                f.write(f"- 音频: {audio_path.name}\n")
                f.write(f"- 语言: {lang}\n")
                f.write(f"- 片段数: {len(segments)}\n\n")
                f.write("## 转译内容\n\n")
                for seg in segments:
                    ts = self._format_time(seg["start"])
                    f.write(f"**[{ts}]** {seg["text"]}\n\n")
            print(f"[GeminiASR] 转译结果已保存: {output_path}")

        print(f"[GeminiASR] 转译完成: {len(segments)} 个片段")
        return {"text": full_text, "segments": segments, "language": lang}

    def _call_direct(self, audio_data: str, mime_type: str, prompt: str) -> str:
        """直接调用 Gemini REST API"""
        url = f"{self.GEMINI_BASE_URL}/models/{self.model}:generateContent?key={self.api_key}"

        # Gemini native format: inline_data
        mime_subtype = mime_type.split("/")[-1]
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": audio_data,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 65536,
            },
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )

        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))

            # 提取文本
            candidates = result.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Gemini API 无返回: {json.dumps(result, ensure_ascii=False)[:500]}")

            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)
            if not text:
                raise RuntimeError("Gemini API 返回空文本")

            return text

        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API 错误 {e.code}: {body[:500]}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"连接 Gemini API 失败: {e.reason}")

    def _call_worker(self, audio_data: str, mime_type: str, prompt: str) -> str:
        """通过 Cloudflare Worker 中转调用 (OpenAI 兼容格式)"""
        url = f"{self.worker_url}/v1/chat/completions"
        mime_subtype = mime_type.split("/")[-1]

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": audio_data, "format": mime_subtype},
                        },
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 65536,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "X-Hawk-Token": self.app_token,
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            choices = result.get("choices", [])
            if not choices:
                raise RuntimeError(f"Worker 无返回: {json.dumps(result, ensure_ascii=False)[:500]}")
            content = choices[0].get("message", {}).get("content", "")
            if not content:
                raise RuntimeError("Worker 返回空文本")
            return content
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Worker API 错误 {e.code}: {body[:500]}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"连接 Worker 失败: {e.reason}")

    def _parse_segments(self, text: str) -> list:
        import re
        segments = []
        pattern = r"\[(\d{1,2}):(\d{2})(?:\.(\d+))?\]\s*"
        lines = text.strip().split("\n")
        current_time = 0.0
        current_text = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            match = re.match(pattern, line)
            if match:
                if current_text:
                    segments.append({"start": current_time, "end": current_time + 5.0, "text": " ".join(current_text)})
                minutes = int(match.group(1))
                seconds = int(match.group(2))
                current_time = minutes * 60 + seconds
                current_text = [line[match.end():].strip()]
            else:
                current_text.append(line)
        if current_text:
            segments.append({"start": current_time, "end": current_time + 5.0, "text": " ".join(current_text)})
        if not segments:
            segments = [{"start": 0.0, "end": 0.0, "text": text.strip()}]
        for i in range(len(segments) - 1):
            segments[i]["end"] = segments[i + 1]["start"]
        if segments:
            segments[-1]["end"] = segments[-1]["start"] + 10.0
        return segments

    def _compress_audio(self, input_path: str) -> str:
        import subprocess
        output_path = tempfile.mktemp(suffix=".mp3")
        cmd = ["ffmpeg", "-y", "-i", input_path, "-acodec", "libmp3lame", "-ab", "64k", "-ar", "16000", "-ac", "1", output_path]
        subprocess.run(cmd, capture_output=True, check=True, timeout=120)
        return output_path

    @staticmethod
    def _format_time(seconds: float) -> str:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"
