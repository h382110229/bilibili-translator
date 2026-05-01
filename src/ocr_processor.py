"""
OCR 文字识别模块
基于 PaddleOCR 的视频帧文字识别
"""

import os
import threading
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: kept for API compat
from dataclasses import dataclass, field


@dataclass
class OCRResult:
    """单帧 OCR 结果"""
    frame_path: str
    timestamp: float          # 帧对应的时间点（秒）
    texts: list[str] = field(default_factory=list)      # 识别出的文字列表
    confidences: list[float] = field(default_factory=list)  # 置信度列表
    raw_result: list = field(default_factory=list)      # PaddleOCR 原始结果

    @property
    def text(self) -> str:
        """合并所有识别文字"""
        return " ".join(self.texts)

    @property
    def avg_confidence(self) -> float:
        """平均置信度"""
        if not self.confidences:
            return 0.0
        return sum(self.confidences) / len(self.confidences)


class OCRProcessor:
    """基于 PaddleOCR 的视频帧文字识别"""

    # 可用模型预设
    MODELS = {
        "server": {
            "det": "PP-OCRv5_server_det",
            "rec": "PP-OCRv5_server_rec",
        },
        "mobile": {
            "det": "PP-OCRv5_mobile_det",
            "rec": "PP-OCRv5_mobile_rec",
        },
        "mobile-v4": {
            "det": "PP-OCRv4_mobile_det",
            "rec": "PP-OCRv4_mobile_rec",
        },
    }

    def __init__(
        self,
        lang: str = "ch",
        model_type: str = "server",
    ):
        """
        Args:
            lang: 语言（ch=中英文混合, en=英文）
            model_type: 模型类型，可选 "server"(默认), "mobile", "mobile-v4"
                       server=高精度慢速, mobile=轻量快速(5-10x提速)
        """
        self.lang = lang
        self.model_type = model_type
        self._ocr = None
        self._init_lock = threading.Lock()

    @property
    def ocr(self):
        """懒加载 PaddleOCR 实例（线程安全）"""
        if self._ocr is None:
            with self._init_lock:
                if self._ocr is None:
                    try:
                        self._init_ocr()
                    except ImportError:
                        raise RuntimeError(
                            "PaddleOCR 未安装\n"
                            "请安装: pip install paddleocr paddlepaddle"
                        )
        return self._ocr

    def _init_ocr(self):
        """初始化 PaddleOCR 实例"""
        from paddleocr import PaddleOCR

        if self.model_type in self.MODELS:
            det_model = self.MODELS[self.model_type]["det"]
            rec_model = self.MODELS[self.model_type]["rec"]
            print(f"[OCRProcessor] 使用模型: {self.model_type} (det={det_model}, rec={rec_model})")
        else:
            det_model = None
            rec_model = None
            print(f"[OCRProcessor] 使用默认模型 (lang={self.lang})")

        # PaddleOCR 3.x：关闭 doc preprocessor，视频帧不需要文档矫正
        # 注意：指定模型名称时 lang 会被忽略，不传 lang 可消除 warning
        kwargs = dict(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )
        if not det_model:
            kwargs["lang"] = self.lang
        if det_model:
            kwargs["text_detection_model_name"] = det_model
        if rec_model:
            kwargs["text_recognition_model_name"] = rec_model

        self._ocr = PaddleOCR(**kwargs)
        print(f"[OCRProcessor] PaddleOCR 已初始化 (lang={self.lang}, model={self.model_type})")

    def recognize_frame(
        self,
        image_path: str,
        timestamp: float = 0.0,
        confidence_threshold: float = 0.3
    ) -> OCRResult:
        """
        识别单帧图片中的文字

        Args:
            image_path: 图片文件路径
            timestamp: 帧对应的时间点（秒）
            confidence_threshold: 置信度阈值，低于此值的结果被过滤

        Returns:
            OCRResult 对象
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        # PaddleOCR 3.x 使用 predict() 方法
        raw_list = self.ocr.predict(image_path)

        result = OCRResult(
            frame_path=image_path,
            timestamp=timestamp,
            raw_result=raw_list
        )

        if not raw_list:
            return result

        # PaddleOCR 3.x 返回 OCRResult 对象列表
        # 数据在 ocr_res.json['res'] 字典中
        for ocr_res in raw_list:
            data = getattr(ocr_res, 'json', None)
            if data and isinstance(data, dict):
                res = data.get('res', {})
                rec_texts = res.get('rec_texts', []) or []
                rec_scores = res.get('rec_scores', []) or []
            else:
                # 兼容旧格式（直接属性访问）
                rec_texts = getattr(ocr_res, 'rec_texts', []) or []
                rec_scores = getattr(ocr_res, 'rec_scores', []) or []

            for text, score in zip(rec_texts, rec_scores):
                if score >= confidence_threshold:
                    result.texts.append(text)
                    result.confidences.append(score)

        return result

    def recognize_frames(
        self,
        frame_paths: list[str],
        interval: int = 5,
        confidence_threshold: float = 0.3,
        skip_empty: bool = True,
        max_workers: int = 1,
    ) -> list[OCRResult]:
        """
        批量识别多帧图片（串行版本）

        ⚠️ PaddleOCR C++ 推理引擎非线程安全，多线程会导致 SIGSEGV。
        必须使用串行模式 (max_workers=1)。

        Args:
            frame_paths: 图片文件路径列表
            interval: 帧间隔（秒），用于计算时间戳
            confidence_threshold: 置信度阈值
            skip_empty: 是否跳过无文字结果的帧
            max_workers: 并发数（强制为1，参数保留兼容）

        Returns:
            OCRResult 列表
        """
        total = len(frame_paths)
        results = []

        print(f"[OCRProcessor] 串行识别 {total} 帧...")

        for i, path in enumerate(frame_paths):
            timestamp = i * interval
            result = self.recognize_frame(
                path, timestamp, confidence_threshold
            )
            completed = i + 1

            if skip_empty and not result.texts:
                pass
            else:
                results.append(result)

            if completed % 10 == 0 or completed == total:
                texts_count = len(result.texts)
                print(
                    f"[OCRProcessor] 进度: {completed}/{total} "
                    f"({os.path.basename(result.frame_path)}) "
                    f"识别到 {texts_count} 个文字区域"
                )

        print(f"[OCRProcessor] 批量识别完成: {len(results)}/{total} 帧有文字")
        return results


    def merge_ocr_with_asr(
        self,
        ocr_results: list[OCRResult],
        asr_segments: list[dict],
        time_tolerance: float = 2.0
    ) -> list[dict]:
        """
        将 OCR 结果与 ASR 结果按时间轴合并

        Args:
            ocr_results: OCR 识别结果列表
            asr_segments: ASR 转译片段列表 [{"start": 0.0, "end": 10.5, "text": "..."}]
            time_tolerance: 时间容差（秒），OCR 与 ASR 片段的时间差在此范围内则合并

        Returns:
            合并后的字幕片段列表
        """
        merged = []

        for ocr in ocr_results:
            ocr_time = ocr.timestamp
            ocr_text = ocr.text

            if not ocr_text:
                continue

            # 查找时间最近的 ASR 片段
            best_match = None
            best_distance = float("inf")

            for seg in asr_segments:
                seg_mid = (seg["start"] + seg["end"]) / 2
                distance = abs(ocr_time - seg_mid)
                if distance < best_distance and distance <= time_tolerance:
                    best_distance = distance
                    best_match = seg

            if best_match:
                # 合并 OCR 文字到 ASR 片段
                merged.append({
                    "start": best_match["start"],
                    "end": best_match["end"],
                    "text": best_match["text"],
                    "ocr_text": ocr_text,
                    "combined_text": f"{best_match['text']} [{ocr_text}]",
                    "ocr_confidence": ocr.avg_confidence,
                    "source": "asr+ocr"
                })
            else:
                # 独立的 OCR 文字（无对应 ASR）
                merged.append({
                    "start": ocr_time,
                    "end": ocr_time + time_tolerance,
                    "text": ocr_text,
                    "ocr_text": ocr_text,
                    "combined_text": f"[{ocr_text}]",
                    "ocr_confidence": ocr.avg_confidence,
                    "source": "ocr_only"
                })

        # 添加未匹配的 ASR 片段
        matched_indices = set()
        for m in merged:
            if m.get("source") == "asr+ocr":
                for idx, seg in enumerate(asr_segments):
                    if abs(m["start"] - seg["start"]) < 0.01:
                        matched_indices.add(idx)

        for idx, seg in enumerate(asr_segments):
            if idx not in matched_indices:
                merged.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                    "ocr_text": "",
                    "combined_text": seg["text"],
                    "ocr_confidence": 0.0,
                    "source": "asr_only"
                })

        # 按时间排序
        merged.sort(key=lambda x: x["start"])

        print(f"[OCRProcessor] 合并完成: {len(merged)} 个片段")
        return merged

    @staticmethod
    def save_ocr_results(results: list[OCRResult], output_path: str):
        """保存 OCR 结果为 Markdown"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        lines = [
            "# OCR 识别结果\n",
            f"- **总帧数**: {len(results)}\n",
            "## 逐帧识别\n"
        ]

        for i, r in enumerate(results):
            ts = r.timestamp
            m = int(ts // 60)
            s = int(ts % 60)
            lines.append(f"### 帧 {i+1} ({m:02d}:{s:02d}) - 置信度: {r.avg_confidence:.2f}")
            lines.append(f"![帧截图]({r.frame_path})\n")
            if r.texts:
                for j, (text, conf) in enumerate(zip(r.texts, r.confidences)):
                    lines.append(f"- `{text}` (置信度: {conf:.2f})")
            else:
                lines.append("_未识别到文字_\n")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"[OCRProcessor] OCR 结果已保存: {output_path}")

class GPUOCREngine:
    """GPU 加速 OCR 引擎：ONNX det (GPU) + ONNX rec (CPU)"""

    def __init__(self, device: str = "GPU"):
        self.device = device
        self._engine = None

    def __enter__(self):
        # 从项目根目录导入
        import sys
        from pathlib import Path
        project_root = Path(__file__).parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from ocr_gpu_service_v3 import FullGPUOCREngine
        self._engine = FullGPUOCREngine(device=self.device)
        self._engine.start()
        return self

    def __exit__(self, *exc):
        if self._engine:
            self._engine.stop()
        return False

    def recognize_frame(self, image_path: str, timestamp: float = 0.0) -> OCRResult:
        result = self._engine.recognize_frame(image_path)
        return OCRResult(
            frame_path=image_path,
            timestamp=timestamp,
            texts=result.get("texts", []),
            confidences=result.get("confidences", []),
        )


class HybridOCREngine:
    """混合 OCR 引擎：PaddleOCR det + ONNX rec (CPU)"""

    def __init__(self, device: str = "GPU"):
        self.device = device
        self._engine = None

    def __enter__(self):
        import sys
        from pathlib import Path
        project_root = Path(__file__).parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from ocr_gpu_service_v3 import HybridOCREngine as Hybrid
        self._engine = Hybrid(device=self.device)
        self._engine.start()
        return self

    def __exit__(self, *exc):
        if self._engine:
            self._engine.stop()
        return False

    def recognize_frame(self, image_path: str, timestamp: float = 0.0) -> OCRResult:
        result = self._engine.recognize_frame(image_path)
        return OCRResult(
            frame_path=image_path,
            timestamp=timestamp,
            texts=result.get("texts", []),
            confidences=result.get("confidences", []),
        )
