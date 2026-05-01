#!/usr/bin/env python3
"""
GPU OCR Worker v2 — 基于 ONNX Runtime + OpenVINO EP 的完整 OCR 推理

改进：
- 加入完整 det 模型推理（不再跳过）
- 加入 NMS + 二值化后处理
- 支持多区域 rec 识别
- 进程退出后 GPU 资源自动释放

用法:
    python ocr_gpu_service_v2.py --engine openvino --device GPU --image frame.jpg
    python ocr_gpu_service_v2.py --engine openvino --frames-dir /tmp/frames/ --interval 5 --output /tmp/ocr.json
    python ocr_gpu_service_v2.py --info
    python ocr_gpu_service_v2.py --engine openvino --benchmark --runs 50
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

# ── 配置 ──────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.resolve()

ONNX_DET_MODEL = Path(
    os.environ.get("OCR_DET_MODEL", str(PROJECT_ROOT / "models" / "ppocrv5_det.onnx"))
)
ONNX_REC_MODEL = Path(
    os.environ.get("OCR_REC_MODEL", str(PROJECT_ROOT / "models" / "ppocrv5_rec.onnx"))
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ocr_gpu")


# ── 字符表加载 ────────────────────────────────────────────

def load_char_dict():
    """加载 PP-OCRv5 字符表（18383 chars + blank + padding = 18385）"""
    # 优先从 inference.yml 加载完整字符表
    yml_paths = [
        Path(os.environ.get("OCR_CHAR_YML", "") or ".nonexistent"),
        Path.home() / ".paddlex" / "official_models" / "PP-OCRv5_server_rec" / "inference.yml",
        Path("/home/hawk/.paddlex/official_models/PP-OCRv5_server_rec/inference.yml"),
    ]
    for yml_path in yml_paths:
        if yml_path and yml_path.exists():
            import yaml
            with open(yml_path, "r") as f:
                cfg = yaml.safe_load(f)
            char_dict = cfg.get("PostProcess", {}).get("character_dict", [])
            if char_dict:
                logger.info(f"字符表(yml): {yml_path} ({len(char_dict)} chars)")
                return ["<blank>"] + char_dict + [" "]  # 18385

    # 从 txt 文件加载
    txt_paths = [
        Path(os.environ.get("OCR_CHAR_TXT", "") or ".nonexistent"),
        PROJECT_ROOT / "models" / "ppocrv5_chars.txt",
    ]
    for p in txt_paths:
        if p and p.exists():
            with open(p, "r", encoding="utf-8") as f:
                chars = [line.strip() for line in f if line.strip()]
            logger.info(f"字符表(txt): {p} ({len(chars)} chars)")
            return ["<blank>"] + chars + [" "]  # +1 for padding/space

    raise FileNotFoundError("字符表未找到。需要 ppocrv5_chars.txt 或 inference.yml")


# ── 图像读取（不依赖 cv2）─────────────────────────────────

def imread_numpy(image_path: str):
    """用 PIL 读取图片，返回 numpy BGR 数组（兼容 cv2 格式）"""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    # RGB → BGR（保持和 cv2.imread 一致）
    return arr[:, :, ::-1].copy()


# ── CTC 解码器 ─────────────────────────────────────────────

class CTCGreedyDecoder:
    def __init__(self, char_list):
        self.blank_idx = 0
        self.idx2char = {i + 1: c for i, c in enumerate(char_list)}

    def decode(self, logits):
        results = []
        for b in range(logits.shape[0]):
            pred_idx = np.argmax(logits[b], axis=-1)
            pred_prob = np.max(self._softmax(logits[b]), axis=-1)
            prev = -1
            chars, confs = [], []
            for i, idx in enumerate(pred_idx):
                if idx == self.blank_idx or idx == prev:
                    prev = idx
                    continue
                prev = idx
                if idx in self.idx2char:
                    chars.append(self.idx2char[idx])
                    confs.append(float(pred_prob[i]))
            text = "".join(chars)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            results.append({"text": text, "confidence": avg_conf})
        return results

    @staticmethod
    def _softmax(x):
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)


# ── det 后处理 ─────────────────────────────────────────────

def det_postprocess(det_output, src_h, src_w, thresh=0.3):
    """
    det 模型输出后处理：二值化 + 连通域分析 + 多边形检测
    
    Args:
        det_output: (1, 1, H, W) 模型输出
        src_h, src_w: 原始图片尺寸
        thresh: 二值化阈值
    
    Returns:
        list of {"box": [[x1,y1],[x2,y2],...], "score": float}
    """
    from PIL import Image
    
    heatmap = det_output[0, 0]  # (H, W)
    
    # 二值化
    binary = (heatmap > thresh).astype(np.uint8) * 255
    
    # 用 PIL 做简单的连通域分析（避免依赖 cv2）
    # 改用 numpy 实现 flood fill
    visited = np.zeros_like(binary, dtype=bool)
    boxes = []
    
    # 下采样加速（大图时）
    scale = max(1, min(binary.shape) // 320)
    if scale > 1:
        small = binary[::scale, ::scale]
    else:
        small = binary
    
    small_h, small_w = small.shape
    small_visited = np.zeros_like(small, dtype=bool)
    
    for y in range(small_h):
        for x in range(small_w):
            if small[y, x] == 0 or small_visited[y, x]:
                continue
            # BFS 找连通域
            queue = [(y, x)]
            small_visited[y, x] = True
            min_y, max_y, min_x, max_x = y, y, x, x
            count = 0
            while queue:
                cy, cx = queue.pop()
                count += 1
                for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ny, nx = cy+dy, cx+dx
                    if 0 <= ny < small_h and 0 <= nx < small_w and not small_visited[ny, nx] and small[ny, nx] > 0:
                        small_visited[ny, nx] = True
                        queue.append((ny, nx))
                        min_y, max_y = min(min_y, ny), max(max_y, ny)
                        min_x, max_x = min(min_x, nx), max(max_x, nx)
            
            if count < 10:  # 过滤太小的区域
                continue
            
            # 映射回原图坐标
            real_min_y = min_y * scale
            real_max_y = min((max_y + 1) * scale, src_h)
            real_min_x = min_x * scale
            real_max_x = min((max_x + 1) * scale, src_w)
            
            # 计算平均置信度
            region = heatmap[real_min_y:real_max_y, real_min_x:real_max_x]
            score = float(np.mean(region)) if region.size > 0 else 0.0
            
            boxes.append({
                "box": [real_min_x, real_min_y, real_max_x, real_max_y],
                "score": score,
            })
    
    return boxes


def det_postprocess_simple(det_output, src_h, src_w, thresh=0.3):
    """
    简化版 det 后处理：阈值 + 连通域分析 + 多区域外接矩形
    """
    from collections import deque
    
    heatmap = det_output[0, 0]
    binary = (heatmap > thresh).astype(np.uint8)
    
    visited = np.zeros_like(binary, dtype=bool)
    regions = []
    
    for y in range(binary.shape[0]):
        for x in range(binary.shape[1]):
            if binary[y, x] == 0 or visited[y, x]:
                continue
            # BFS 连通域
            queue = deque([(y, x)])
            visited[y, x] = True
            min_y, max_y, min_x, max_x = y, y, x, x
            count = 0
            while queue:
                cy, cx = queue.popleft()
                count += 1
                for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ny, nx = cy+dy, cx+dx
                    if 0 <= ny < binary.shape[0] and 0 <= nx < binary.shape[1] and not visited[ny, nx] and binary[ny, nx] > 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
                        min_y, max_y = min(min_y, ny), max(max_y, ny)
                        min_x, max_x = min(min_x, nx), max(max_x, nx)
            
            if count < 20:  # 过滤小区域
                continue
            
            scale_x = src_w / heatmap.shape[1]
            scale_y = src_h / heatmap.shape[0]
            
            real_min_x = int(min_x * scale_x)
            real_max_x = int(max_x * scale_x)
            real_min_y = int(min_y * scale_y)
            real_max_y = int(max_y * scale_y)
            
            region_hm = heatmap[min_y:max_y+1, min_x:max_x+1]
            score = float(np.mean(region_hm)) if region_hm.size > 0 else 0.0
            
            regions.append({
                "box": [real_min_x, real_min_y, real_max_x, real_max_y],
                "score": score,
            })
    
    return regions


# ── ONNX 推理引擎 ────────────────────────────────────────

class ONNXOCREngine:
    """ONNX Runtime + OpenVINO EP OCR 推理引擎（上下文管理器）"""

    def __init__(
        self,
        det_model: Path = ONNX_DET_MODEL,
        rec_model: Path = ONNX_REC_MODEL,
        device: str = "GPU",
        precision: str = "FP32",
    ):
        self.det_model = det_model
        self.rec_model = rec_model
        self.device = device
        self.precision = precision
        self._det_sess = None
        self._rec_sess = None
        self._decoder = None
        self._providers = []

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        import onnxruntime as ort

        available = ort.get_available_providers()
        logger.info(f"ORT version: {ort.__version__}")
        logger.info(f"ORT providers: {available}")

        if "OpenVINOExecutionProvider" not in available:
            raise RuntimeError("OpenVINO EP 未安装。pip install onnxruntime-openvino")

        if self.device == "GPU":
            self._providers = [
                ("OpenVINOExecutionProvider", {"device_type": "GPU", "precision": self.precision}),
                "CPUExecutionProvider",
            ]
        else:
            self._providers = ["CPUExecutionProvider"]

        logger.info(f"加载检测模型: {self.det_model}")
        self._det_sess = ort.InferenceSession(str(self.det_model), providers=self._providers)
        logger.info(f"  EP: {self._det_sess.get_providers()}")

        logger.info(f"加载识别模型: {self.rec_model}")
        self._rec_sess = ort.InferenceSession(str(self.rec_model), providers=self._providers)
        logger.info(f"  EP: {self._rec_sess.get_providers()}")

        char_list = load_char_dict()
        self._decoder = CTCGreedyDecoder(char_list)

        self._warmup()
        logger.info(f"引擎就绪 (device={self.device})")

    def stop(self):
        if self._det_sess is None:
            return
        logger.info("释放 ONNX 引擎资源...")
        self._det_sess = None
        self._rec_sess = None
        self._decoder = None
        import gc
        gc.collect()
        logger.info("引擎已停止")

    def _warmup(self, n=3):
        det_inp = self._det_sess.get_inputs()[0]
        rec_inp = self._rec_sess.get_inputs()[0]
        det_shape = [1, 3, 640, 640]
        rec_shape = [1, 3, 48, 320]
        det_data = np.random.randn(*det_shape).astype(np.float32)
        rec_data = np.random.randn(*rec_shape).astype(np.float32)
        for _ in range(n):
            self._det_sess.run(None, {det_inp.name: det_data})
            self._rec_sess.run(None, {rec_inp.name: rec_data})
        logger.info("预热完成")

    def _rec_resize(self, img):
        """RecResizeImg: resize height to 48, pad width to 320"""
        from PIL import Image
        h, w = img.shape[:2]
        ratio = w / h
        target_w = min(320, int(48 * ratio))
        pil = Image.fromarray(img).resize((target_w, 48), Image.BILINEAR)
        padded = Image.new('RGB', (320, 48), (127, 127, 127))
        padded.paste(pil, (0, 0))
        return np.array(padded)

    def recognize_frame(self, image_path: str) -> dict:
        """
        完整 OCR pipeline：det → 后处理 → crop → rec
        """
        from PIL import Image
        from PIL import Image
        t0 = time.perf_counter()

        img = imread_numpy(image_path)
        if img is None:
            return {"texts": [], "confidences": [], "elapsed_ms": 0, "error": "read_failed"}

        h, w = img.shape[:2]
        det_inp = self._det_sess.get_inputs()[0]
        rec_inp = self._rec_sess.get_inputs()[0]

        # ── Step 1: det 推理 ──
        det_size = 640
        scale = det_size / max(h, w)
        new_h = max(32, int(h * scale) // 32 * 32)
        new_w = max(32, int(w * scale) // 32 * 32)

        pil_img = Image.fromarray(img[:, :, ::-1])  # BGR → RGB
        resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
        arr = np.array(resized).astype(np.float32) / 255.0
        tensor = arr.transpose(2, 0, 1)[np.newaxis, ...]

        det_out = self._det_sess.run(None, {det_inp.name: tensor})

        # ── Step 2: det 后处理 ──
        boxes = det_postprocess_simple(det_out[0], h, w)
        if not boxes:
            boxes = [{"box": [0, 0, w, h], "score": 1.0}]

        # ── Step 3: 对每个检测区域做 rec ──
        all_texts = []
        all_confs = []

        for det in boxes:
            box = det["box"]
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue

            crop = img[y1:y2, x1:x2]
            resized = self._rec_resize(crop)
            rec_tensor = resized.astype(np.float32) / 255.0
            rec_tensor = rec_tensor.transpose(2, 0, 1)[np.newaxis, ...]

            rec_out = self._rec_sess.run(None, {rec_inp.name: rec_tensor})
            decoded = self._decoder.decode(rec_out[0])
            if decoded and decoded[0]["text"]:
                all_texts.append(decoded[0]["text"])
                all_confs.append(decoded[0]["confidence"])

        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "texts": all_texts,
            "confidences": all_confs,
            "elapsed_ms": elapsed,
        }


# ── PaddleOCR 包装器（CPU fallback）──────────────────────

class PaddleOCREngine:
    def __init__(self, lang="ch", model_type="server", device=None):
        self.lang = lang
        self.model_type = model_type
        self._ocr = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        from paddleocr import PaddleOCR
        self._ocr = PaddleOCR(
            lang=self.lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )
        logger.info("PaddleOCR 引擎就绪")

    def stop(self):
        self._ocr = None
        import gc
        gc.collect()
        logger.info("PaddleOCR 引擎已停止")

    def recognize_frame(self, image_path: str) -> dict:
        from PIL import Image
        t0 = time.perf_counter()
        raw_list = self._ocr.predict(image_path)
        texts, confs = [], []
        if raw_list:
            for ocr_res in raw_list:
                data = getattr(ocr_res, "json", None)
                if data and isinstance(data, dict):
                    res = data.get("res", {})
                    rec_texts = res.get("rec_texts", []) or []
                    rec_scores = res.get("rec_scores", []) or []
                else:
                    rec_texts = getattr(ocr_res, "rec_texts", []) or []
                    rec_scores = getattr(ocr_res, "rec_scores", []) or []
                for t, s in zip(rec_texts, rec_scores):
                    texts.append(t)
                    confs.append(s)
        elapsed = (time.perf_counter() - t0) * 1000
        return {"texts": texts, "confidences": confs, "elapsed_ms": elapsed}


# ── 命令处理 ──────────────────────────────────────────────

def cmd_info():
    import onnxruntime as ort
    print(f"ONNX Runtime: {ort.__version__}")
    print(f"Providers: {ort.get_available_providers()}")
    print(f"OpenVINO EP: {'✅' if 'OpenVINOExecutionProvider' in ort.get_available_providers() else '❌'}")
    if "OpenVINOExecutionProvider" in ort.get_available_providers():
        try:
            import openvino as ov
            core = ov.Core()
            print(f"OpenVINO: {ov.__version__}")
            for dev in core.available_devices:
                name = core.get_property(dev, "FULL_DEVICE_NAME")
                print(f"  {dev}: {name}")
        except ImportError:
            print("  (openvino Python 包未安装)")
    print(f"\n模型文件:")
    for name, path in [("det", ONNX_DET_MODEL), ("rec", ONNX_REC_MODEL)]:
        ok = path.exists()
        size = path.stat().st_size / 1024 / 1024 if ok else 0
        print(f"  {name}: {'✅' if ok else '❌'} {path} ({size:.1f}MB)")


def cmd_benchmark(args):
    engine_cls = ONNXOCREngine if args.engine == "openvino" else PaddleOCREngine
    from PIL import Image

    # 创建测试图片
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    test_path = "/tmp/ocr_bench.png"
    Image.fromarray(test_img).save(test_path)

    with engine_cls(device=args.device if args.engine == "openvino" else "CPU") as engine:
        print(f"\n引擎: {args.engine}, 设备: {args.device}")
        # 预热
        for _ in range(5):
            engine.recognize_frame(test_path)
        # 测试
        times = []
        for i in range(args.runs):
            r = engine.recognize_frame(test_path)
            times.append(r["elapsed_ms"])
        print(f"\n结果 ({args.runs} 次):")
        print(f"  avg: {np.mean(times):.1f}ms")
        print(f"  p50: {np.percentile(times, 50):.1f}ms")
        print(f"  p95: {np.percentile(times, 95):.1f}ms")


def cmd_recognize(args):
    if args.engine == "openvino":
        if not ONNX_DET_MODEL.exists() or not ONNX_REC_MODEL.exists():
            logger.warning("ONNX 模型不存在，fallback 到 PaddleOCR")
            engine_cls = PaddleOCREngine
        else:
            engine_cls = ONNXOCREngine
    else:
        engine_cls = PaddleOCREngine

    with engine_cls(
        device=args.device if args.engine == "openvino" else "CPU",
    ) as engine:
        if args.image:
            result = engine.recognize_frame(args.image)
            print(json.dumps(result, ensure_ascii=False, indent=2))

        elif args.frames_dir:
            frames_dir = Path(args.frames_dir)
            image_files = sorted(
                list(frames_dir.glob("*.jpg"))
                + list(frames_dir.glob("*.png"))
                + list(frames_dir.glob("*.jpeg"))
            )
            logger.info(f"找到 {len(image_files)} 帧")

            results = []
            total = len(image_files)
            t_start = time.perf_counter()

            for i, img_path in enumerate(image_files):
                result = engine.recognize_frame(str(img_path))
                result["path"] = str(img_path)
                result["index"] = i
                result["timestamp"] = i * args.interval
                results.append(result)

                if (i + 1) % 20 == 0 or i == total - 1:
                    elapsed = time.perf_counter() - t_start
                    fps = (i + 1) / elapsed if elapsed > 0 else 0
                    logger.info(f"进度: {i+1}/{total} ({fps:.1f} fps, elapsed={elapsed:.0f}s)")

            total_time = time.perf_counter() - t_start
            logger.info(f"完成: {total} 帧, {total_time:.1f}s, 平均 {total/total_time:.1f} fps")

            if args.output:
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                logger.info(f"结果已保存: {args.output}")
            else:
                print(json.dumps(results, ensure_ascii=False, indent=2))


# ── 主入口 ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GPU OCR 推理服务 v2（按需启停）")
    parser.add_argument("--engine", choices=["openvino", "paddle"], default="paddle")
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--image", help="单张图片路径")
    parser.add_argument("--frames-dir", help="帧图片目录")
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--output", help="输出 JSON 路径")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--runs", type=int, default=50)

    args = parser.parse_args()

    if args.info:
        cmd_info()
    elif args.benchmark:
        cmd_benchmark(args)
    elif args.image or args.frames_dir:
        cmd_recognize(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
