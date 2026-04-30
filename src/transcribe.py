"""
whisper-cli ASR 转译模块
通过 subprocess 调用 whisper-cli 进行语音识别
"""

import subprocess
import os
import json
import re
from pathlib import Path
from typing import Optional


class WhisperTranslator:
    """基于 whisper-cli 的语音转文字"""
    
    def __init__(
        self,
        model_path: str,
        whisper_cli: str = "whisper-cli",
        language: str = "zh",
        threads: int = 4
    ):
        self.model_path = model_path
        self.whisper_cli = whisper_cli
        self.language = language
        self.threads = threads
        
        self._verify_setup()
    
    def _verify_setup(self):
        """验证 whisper-cli 和模型文件"""
        # 检查 whisper-cli
        try:
            result = subprocess.run(
                [self.whisper_cli, "--help"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                raise RuntimeError("whisper-cli 验证失败")
        except FileNotFoundError:
            raise RuntimeError(
                f"whisper-cli 未找到\n"
                f"请安装: brew install whisper-cpp"
            )
        
        # 检查模型文件
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"模型文件不存在: {self.model_path}\n"
                f"请从 HF Mirror 下载: "
                f"https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
            )
        
        size_mb = os.path.getsize(self.model_path) / 1024 / 1024
        print(f"[WhisperTranslator] 模型已加载: {self.model_path} ({size_mb:.0f}MB)")
    
    def transcribe(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        language: Optional[str] = None
    ) -> dict:
        """
        转译音频文件
        
        Args:
            audio_path: 音频文件路径（WAV/MP3/FLAC/OGG）
            output_path: 输出文本路径（可选）
            language: 语言代码（默认 zh）
        
        Returns:
            {
                "text": "完整转译文本",
                "segments": [
                    {"start": 0.0, "end": 10.5, "text": "..."},
                    ...
                ],
                "language": "zh"
            }
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        lang = language or self.language
        
        cmd = [
            self.whisper_cli,
            "-m", self.model_path,
            "-l", lang,
            "-t", str(self.threads),
            "--split-on-word",
            "--output-txt",   # 同时输出 txt
            audio_path
        ]
        
        print(f"[WhisperTranslator] 开始转译: {Path(audio_path).name}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600  # 10分钟超时
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"转译失败: {result.stderr}")
        
        # 解析输出
        segments = self._parse_output(result.stdout)
        
        output = {
            "text": " ".join(s["text"] for s in segments),
            "segments": segments,
            "language": lang
        }
        
        # 保存到文件
        if output_path:
            self._save_output(output, output_path)
        
        print(f"[WhisperTranslator] 转译完成: {len(segments)} 个片段")
        
        return output
    
    def _parse_output(self, raw_output: str) -> list[dict]:
        """
        解析 whisper-cli 的输出格式
        
        输出格式示例:
        [00:00:00.000 --> 00:00:10.500]  "Hello world"
        """
        segments = []
        
        # 匹配时间戳行
        # 格式: [00:00:00.000 --> 00:00:10.500]   Text content
        pattern = re.compile(
            r'\[(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*'
            r'(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]\s+(.*)'
        )
        
        for match in pattern.finditer(raw_output):
            start_h, start_m, start_s, start_ms = (
                int(match.group(1)), int(match.group(2)),
                int(match.group(3)), int(match.group(4))
            )
            end_h, end_m, end_s, end_ms = (
                int(match.group(5)), int(match.group(6)),
                int(match.group(7)), int(match.group(8))
            )
            text = match.group(9).strip()
            
            start_time = start_h * 3600 + start_m * 60 + start_s + start_ms / 1000
            end_time = end_h * 3600 + end_m * 60 + end_s + end_ms / 1000
            
            segments.append({
                "start": round(start_time, 2),
                "end": round(end_time, 2),
                "text": text
            })
        
        return segments
    
    def _save_output(self, output: dict, output_path: str):
        """保存转译结果为 Markdown"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        
        lines = [
            "# 音频转译结果\n",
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
        
        print(f"[WhisperTranslator] 结果已保存: {output_path}")
    
    @staticmethod
    def _format_time(seconds: float) -> str:
        """格式化时间为 MM:SS"""
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"
