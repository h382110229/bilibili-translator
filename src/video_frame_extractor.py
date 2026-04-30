"""
视频帧提取模块
- 从视频中提取关键帧/截图
- 支持按时间间隔或固定帧数提取
- 为 OCR 提供输入图像
"""

import subprocess
import os
import json
from pathlib import Path
from typing import Optional


class VideoFrameExtractor:
    """基于 FFmpeg 的视频帧提取"""

    def __init__(self, ffmpeg_path: str = "ffmpeg", ffprobe_path: str = "ffprobe"):
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path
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
            print(f"[VideoFrameExtractor] FFmpeg 已就绪")
        except FileNotFoundError:
            raise RuntimeError(
                f"FFmpeg 未找到: {self.ffmpeg_path}\n"
                f"请安装: brew install ffmpeg"
            )

    def get_video_info(self, video_path: str) -> dict:
        """
        获取视频信息（时长、分辨率、帧率等）
        """
        cmd = [
            self.ffprobe_path,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(f"获取视频信息失败: {result.stderr}")

        info = json.loads(result.stdout)
        video_stream = next(
            (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
            None
        )
        if not video_stream:
            raise RuntimeError("未找到视频流")

        duration = float(info.get("format", {}).get("duration", 0))
        width = int(video_stream.get("width", 0))
        height = int(video_stream.get("height", 0))
        fps_parts = video_stream.get("r_frame_rate", "0/1").split("/")
        fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else 0

        return {
            "duration": duration,
            "width": width,
            "height": height,
            "fps": fps,
            "codec": video_stream.get("codec_name", "unknown")
        }

    def extract_frames(
        self,
        video_path: str,
        output_dir: str,
        interval: int = 5,
        quality: int = 2
    ) -> list[str]:
        """
        按时间间隔提取视频帧

        Args:
            video_path: 视频文件路径
            output_dir: 输出目录
            interval: 提取间隔（秒），默认每5秒一帧
            quality: JPEG 质量（1=最好，31=最差），默认2

        Returns:
            提取的帧文件路径列表
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        os.makedirs(output_dir, exist_ok=True)

        # 使用 FFmpeg 按间隔提取帧
        # -vf "fps=1/interval" 表示每 interval 秒提取一帧
        # 使用纯英文文件名避免 ffmpeg image2 中文/特殊字符问题
        import re
        safe_stem = re.sub(r'[^\w\-]', '_', video_path.stem)[:80]
        output_pattern = os.path.join(output_dir, f"{safe_stem}_frame_%06d.jpg")
        fps_value = f"1/{interval}"

        cmd = [
            self.ffmpeg_path,
            "-i", str(video_path),
            "-vf", f"fps={fps_value}",
            "-q:v", str(quality),
            "-y",
            output_pattern
        ]

        print(f"[VideoFrameExtractor] 提取帧: {video_path.name} (间隔={interval}s)")
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600
        )

        if result.returncode != 0:
            raise RuntimeError(f"帧提取失败: {result.stderr}")

        # 收集输出文件（使用 safe_stem 匹配，与输出 pattern 一致）
        frames = sorted([
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.startswith(f"{safe_stem}_frame_") and f.endswith(".jpg")
        ])

        print(f"[VideoFrameExtractor] 提取完成: {len(frames)} 帧")
        return frames

    def extract_frames_dedup(
        self,
        video_path: str,
        output_dir: str,
        interval: int = 10,
        quality: int = 3,
        similarity_threshold: float = 0.92,
        max_frames: int = 60,
    ) -> list[tuple[str, float]]:
        """
        按时间间隔提取视频帧，并去除相似/重复帧。
        返回 (frame_path, timestamp_seconds) 列表，后续 OCR 可直接使用时间戳。

        Args:
            video_path: 视频文件路径
            output_dir: 输出目录
            interval: 提取间隔（秒），默认每10秒一帧
            quality: JPEG 质量（1=最好，31=最差），默认3（稍低质量加速OCR）
            similarity_threshold: 相似度阈值（0-1），高于此值视为重复帧，默认0.92
            max_frames: 最大帧数上限，默认60（防止超长视频爆内存）

        Returns:
            [(frame_path, timestamp), ...] 去重后的帧列表
        """
        from PIL import Image
        import hashlib

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        # 先按间隔提取到临时目录
        tmp_dir = os.path.join(output_dir, "_raw_frames")
        os.makedirs(tmp_dir, exist_ok=True)

        output_pattern = os.path.join(tmp_dir, "frame_%06d.jpg")
        fps_value = f"1/{interval}"

        cmd = [
            self.ffmpeg_path,
            "-i", str(video_path),
            "-vf", f"fps={fps_value}",
            "-q:v", str(quality),
            "-y",
            output_pattern
        ]

        print(f"[VideoFrameExtractor] 提取帧(去重模式): {video_path.name} (间隔={interval}s)")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"帧提取失败: {result.stderr}")

        raw_frames = sorted([
            os.path.join(tmp_dir, f)
            for f in os.listdir(tmp_dir)
            if f.startswith("frame_") and f.endswith(".jpg")
        ])

        # 限制最大帧数
        if len(raw_frames) > max_frames:
            # 均匀采样
            step = len(raw_frames) / max_frames
            indices = [int(i * step) for i in range(max_frames)]
            raw_frames = [raw_frames[i] for i in indices]
            print(f"  帧数超限({len(raw_frames)}>{max_frames})，均匀采样到 {max_frames} 帧")

        # 去重：感知哈希比较
        os.makedirs(output_dir, exist_ok=True)
        deduped: list[tuple[str, float]] = []
        prev_hash = None
        skipped = 0

        for i, fp in enumerate(raw_frames):
            timestamp = i * interval
            try:
                img = Image.open(fp).convert("L").resize((16, 16), Image.BILINEAR)
                curr_hash = hashlib.md5(img.tobytes()).hexdigest()
            except Exception:
                curr_hash = None

            if curr_hash and prev_hash and curr_hash == prev_hash:
                skipped += 1
                continue

            # 保存到正式输出目录
            out_name = f"dedup_frame_{len(deduped)+1:04d}.jpg"
            out_path = os.path.join(output_dir, out_name)
            os.rename(fp, out_path)
            deduped.append((out_path, timestamp))
            prev_hash = curr_hash

        # 清理临时目录
        import shutil
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)

        print(f"[VideoFrameExtractor] 去重完成: {len(raw_frames)} → {len(deduped)} 帧 (跳过 {skipped} 重复)")
        return deduped

    def extract_keyframes(
        self,
        video_path: str,
        output_dir: str,
        quality: int = 2
    ) -> list[str]:
        """
        提取视频关键帧（I-frame）
        关键帧是视频中的完整画面，适合 OCR

        Args:
            video_path: 视频文件路径
            output_dir: 输出目录
            quality: JPEG 质量

        Returns:
            关键帧文件路径列表
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        os.makedirs(output_dir, exist_ok=True)

        # 使用纯英文文件名避免 ffmpeg image2 中文/特殊字符问题
        import re
        safe_stem = re.sub(r'[^\w\-]', '_', video_path.stem)[:80]
        output_pattern = os.path.join(output_dir, f"{safe_stem}_keyframe_%06d.jpg")

        # 只提取 I-frame（关键帧）
        cmd = [
            self.ffmpeg_path,
            "-i", str(video_path),
            "-vf", "select=eq(pict_type\\,I)",
            "-vsync", "vfr",
            "-q:v", str(quality),
            "-y",
            output_pattern
        ]

        print(f"[VideoFrameExtractor] 提取关键帧: {video_path.name}")
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600
        )

        if result.returncode != 0:
            raise RuntimeError(f"关键帧提取失败: {result.stderr}")

        frames = sorted([
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.startswith(f"{safe_stem}_keyframe_") and f.endswith(".jpg")
        ])

        print(f"[VideoFrameExtractor] 关键帧提取完成: {len(frames)} 帧")
        return frames

    def extract_frame_at(
        self,
        video_path: str,
        output_path: str,
        timestamp: float,
        quality: int = 2
    ) -> str:
        """
        提取指定时间点的单帧

        Args:
            video_path: 视频文件路径
            output_path: 输出图片路径
            timestamp: 时间点（秒）
            quality: JPEG 质量

        Returns:
            帧文件路径
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        h = int(timestamp // 3600)
        m = int((timestamp % 3600) // 60)
        s = timestamp % 60
        time_str = f"{h:02d}:{m:02d}:{s:06.3f}"

        cmd = [
            self.ffmpeg_path,
            "-ss", time_str,
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", str(quality),
            "-y",
            output_path
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60
        )

        if result.returncode != 0:
            raise RuntimeError(f"帧提取失败: {result.stderr}")

        return output_path
