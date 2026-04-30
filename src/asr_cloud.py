"""
ASR 云端模块 — Groq Whisper API
基于 OpenAI 兼容接口，使用 whisper-large-v3 模型

API Key 获取: https://console.groq.com
免费额度充足，国内可访问（延迟 ~0.8s）
"""

import subprocess
import os
import re
import tempfile
from pathlib import Path
from typing import Optional


class GroqASR:
    """基于 Groq Whisper API 的云端语音转文字"""

    # Groq Whisper 支持的模型
    MODELS = {
        "large-v3": "whisper-large-v3",          # 最佳质量
        "large-v3-turbo": "whisper-large-v3-turbo",  # 速度更快，质量略低
        "base": "whisper-large-v3-turbo",          # 映射到 turbo（Groq 无纯 base）
    }

    def __init__(
        self,
        api_key: str,
        model: str = "large-v3-turbo",
        language: str = "zh",
        base_url: str = "https://api.groq.com/openai/v1",
    ):
        """
        Args:
            api_key: Groq API Key (gsk_xxxxx)
            model: 模型名 (large-v3 / large-v3-turbo)
            language: 语言代码 (zh=en=ja=...)
            base_url: API 端点（默认 Groq）
        """
        self.api_key = api_key
        self.model = self.MODELS.get(model, model)
        self.language = language
        self.base_url = base_url.rstrip("/")

        # 延迟导入 openai SDK
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        except ImportError:
            raise RuntimeError(
                "openai SDK 未安装\n"
                "请安装: pip install openai"
            )

        print(f"[GroqASR] 初始化完成 (model={self.model}, lang={self.language})")

    def transcribe(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> dict:
        """
        转译音频文件（长音频自动分段处理）

        Args:
            audio_path: 音频文件路径（mp3/wav/flac/m4a/ogg/webm，最大 25MB）
            output_path: 输出 Markdown 路径（可选）
            language: 语言代码（覆盖默认值）
            prompt: 提示词（帮助模型理解上下文，如技术术语）

        Returns:
            {
                "text": "完整转译文本",
                "segments": [{"start": 0.0, "end": 10.5, "text": "..."}],
                "language": "zh"
            }
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        # Groq 限制 25MB，超过需要压缩
        # 另外 WAV 格式太大，统一压缩为 MP3 以减少上传时间和处理时间
        file_size_mb = audio_path.stat().st_size / 1024 / 1024
        if file_size_mb > 5 or str(audio_path).endswith('.wav'):
            print(f"[GroqASR] 音频文件 {file_size_mb:.1f}MB，压缩中...")
            audio_path = Path(self._compress_audio(str(audio_path)))
            file_size_mb = audio_path.stat().st_size / 1024 / 1024

        lang = language or self.language

        # 长音频分段处理：超过 15MB 或 10 分钟的音频分段
        segment_limit_mb = 15
        segment_duration_s = 300  # 5分钟一段（Groq限流7200秒/小时，小分段更灵活）

        if file_size_mb > segment_limit_mb:
            print(f"[GroqASR] 音频较大 ({file_size_mb:.1f}MB)，分段处理...")
            return self._transcribe_long_audio(
                audio_path, lang, output_path, prompt, segment_duration_s
            )

        print(f"[GroqASR] 开始转译: {audio_path.name} (语言={lang})")
        result = self._transcribe_single(str(audio_path), lang, prompt)

        if output_path:
            self._save_output(result, output_path)
        return result

    def _transcribe_single(self, audio_path: str, lang: str, prompt: str = None) -> dict:
        """转译单个音频文件（短音频）"""
        print(f"[GroqASR] 开始转译: {Path(audio_path).name} (语言={lang})")

        with open(audio_path, "rb") as f:
            response = self.client.audio.transcriptions.create(
                file=(audio_path, f),
                model=self.model,
                language=lang,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
                prompt=prompt or "",
            )

        text = response.text.strip()
        segments = []
        raw_segments = getattr(response, "segments", []) or []
        for seg in raw_segments:
            segments.append({
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip(),
            })

        print(f"[GroqASR] 转译完成: {len(segments)} 个片段, {len(text)} 字符")
        return {"text": text, "segments": segments, "language": lang}

    def _transcribe_long_audio(
        self, audio_path: Path, lang: str, output_path: str, prompt: str, segment_duration_s: int
    ) -> dict:
        """分段转译长音频"""
        import subprocess, tempfile, os

        # 获取音频总时长
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            capture_output=True, text=True, timeout=30
        )
        total_duration = float(probe.stdout.strip())
        print(f"[GroqASR] 音频总时长: {total_duration:.0f}秒 ({total_duration/60:.1f}分钟)")

        # 分段
        all_segments = []
        full_text_parts = []
        offset = 0.0
        seg_idx = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            while offset < total_duration:
                seg_idx += 1
                chunk_path = os.path.join(tmpdir, f"chunk_{seg_idx:03d}.mp3")

                # 截取片段
                duration = min(segment_duration_s, total_duration - offset)
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(audio_path),
                     "-ss", str(offset), "-t", str(duration),
                     "-acodec", "copy", chunk_path],
                    capture_output=True, text=True, timeout=120
                )

                if not os.path.exists(chunk_path) or os.path.getsize(chunk_path) < 1000:
                    print(f"[GroqASR] ⚠ 片段 {seg_idx} 截取失败，跳过")
                    offset += duration
                    continue

                print(f"[GroqASR] 转译片段 {seg_idx}/{(int(total_duration) // segment_duration_s) + 1} "
                      f"({offset:.0f}s-{offset+duration:.0f}s)...")

                chunk_result = self._transcribe_single(chunk_path, lang, prompt)

                # 时间戳偏移
                for seg in chunk_result["segments"]:
                    seg["start"] = round(seg["start"] + offset, 2)
                    seg["end"] = round(seg["end"] + offset, 2)

                all_segments.extend(chunk_result["segments"])
                full_text_parts.append(chunk_result["text"])
                offset += duration

        result = {
            "text": " ".join(full_text_parts),
            "segments": all_segments,
            "language": lang,
        }

        if output_path:
            self._save_output(result, output_path)

        print(f"[GroqASR] 全部分段转译完成: {len(all_segments)} 个片段")
        return result

    def _compress_audio(self, audio_path: str) -> str:
        """将音频压缩到 25MB 以下（转码为 low-bitrate mp3）"""
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp_path = tmp.name
        tmp.close()

        cmd = [
            "ffmpeg", "-i", audio_path,
            "-vn",
            "-acodec", "libmp3lame",
            "-ar", "16000",
            "-ac", "1",
            "-b:a", "64k",
            "-y",
            tmp_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            os.unlink(tmp_path)
            raise RuntimeError(f"音频压缩失败: {result.stderr}")

        size_mb = os.path.getsize(tmp_path) / 1024 / 1024
        print(f"[GroqASR] 压缩完成: {size_mb:.1f}MB")
        return tmp_path

    def _save_output(self, output: dict, output_path: str):
        """保存转译结果为 Markdown"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        lines = [
            "# 音频转译结果 (Groq Whisper)\n",
            f"- **模型**: {self.model}",
            f"- **语言**: {output['language']}",
            f"- **片段数**: {len(output['segments'])}",
            f"- **总字数**: {len(output['text'])}\n",
            "## 完整文本\n",
            output["text"] + "\n",
            "## 分段详情\n",
        ]

        for i, seg in enumerate(output["segments"], 1):
            start_fmt = self._format_time(seg["start"])
            end_fmt = self._format_time(seg["end"])
            lines.append(f"### 片段 {i} ({start_fmt} - {end_fmt})")
            lines.append(f"{seg['text']}\n")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"[GroqASR] 结果已保存: {output_path}")

    @staticmethod
    def _format_time(seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"
