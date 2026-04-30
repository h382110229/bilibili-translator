"""
音频预处理模块
- 从视频中提取音频
- 音频格式转换（转为 16kHz WAV，whisper.cpp 最佳格式）
- 长音频分段处理
"""

import subprocess
import os
import tempfile
from pathlib import Path
from typing import Optional


class AudioProcessor:
    """基于 FFmpeg 的音频预处理"""
    
    def __init__(self, ffmpeg_path: str = "ffmpeg"):
        self.ffmpeg_path = ffmpeg_path
        self._verify_ffmpeg()
    
    def _verify_ffmpeg(self):
        """验证 FFmpeg 是否可用"""
        try:
            result = subprocess.run(
                [self.ffmpeg_path, "-version"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                raise RuntimeError("FFmpeg 验证失败")
            version_line = result.stdout.split("\n")[0]
            print(f"[AudioProcessor] {version_line}")
        except FileNotFoundError:
            raise RuntimeError(
                f"FFmpeg 未找到: {self.ffmpeg_path}\n"
                f"请安装: brew install ffmpeg"
            )
    
    def extract_audio(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        sample_rate: int = 16000,
        channels: int = 1
    ) -> str:
        """
        从视频中提取音频并转为 WAV 格式
        
        Args:
            video_path: 视频文件路径
            output_path: 输出音频路径（默认自动生成）
            sample_rate: 采样率（whisper.cpp 推荐 16000）
            channels: 声道数（1=单声道）
        
        Returns:
            输出音频文件路径
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        if output_path is None:
            output_path = str(video_path.with_suffix(".wav"))
        
        cmd = [
            self.ffmpeg_path,
            "-i", str(video_path),
            "-vn",                    # 不处理视频
            "-acodec", "pcm_s16le",   # 16-bit PCM
            "-ar", str(sample_rate),  # 采样率
            "-ac", str(channels),     # 声道数
            "-y",                     # 覆盖输出
            output_path
        ]
        
        print(f"[AudioProcessor] 提取音频: {video_path.name}")
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"音频提取失败: {result.stderr}")
        
        size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"[AudioProcessor] 音频已保存: {output_path} ({size_mb:.1f}MB)")
        
        return output_path
    
    def get_duration(self, audio_path: str) -> float:
        """获取音频时长（秒）"""
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            audio_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return float(result.stdout.strip())
    
    def split_audio(
        self,
        audio_path: str,
        output_dir: str,
        segment_duration: int = 600  # 10分钟一段
    ) -> list[str]:
        """
        将长音频分段
        
        Args:
            audio_path: 音频文件路径
            output_dir: 输出目录
            segment_duration: 每段时长（秒）
        
        Returns:
            分段文件路径列表
        """
        os.makedirs(output_dir, exist_ok=True)
        
        duration = self.get_duration(audio_path)
        segments = []
        
        for start in range(0, int(duration), segment_duration):
            segment_path = os.path.join(
                output_dir,
                f"segment_{start // segment_duration:04d}.wav"
            )
            cmd = [
                self.ffmpeg_path,
                "-i", audio_path,
                "-ss", str(start),
                "-t", str(segment_duration),
                "-acodec", "copy",
                "-y",
                segment_path
            ]
            subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if os.path.exists(segment_path):
                segments.append(segment_path)
        
        print(f"[AudioProcessor] 分段完成: {len(segments)} 段")
        return segments
