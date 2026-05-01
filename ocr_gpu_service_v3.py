#!/usr/bin/env python3
"""
GPU OCR Worker v3 — 支持三种引擎模式

1. FullGPUOCREngine: ONNX det (GPU) + ONNX rec (CPU) — 最佳性能
2. HybridOCREngine: PaddleOCR det + ONNX rec (CPU) — 最佳精度
3. PaddleOCREngine: 纯 PaddleOCR (CPU) — 基准

注意: PP-OCRv5 rec 模型在 OpenVINO GPU 上输出异常(全 blank)，
      rec 必须用 CPU 推理。det 模型在 GPU 上可正常加速。

用法:
    python ocr_gpu_service_v3.py --engine full-gpu --image frame.jpg
    python ocr_gpu_service_v3.py --engine hybrid --image frame.jpg
    python ocr_gpu_service_v3.py --engine paddle --image frame.jpg
    python ocr_gpu_service_v3.py --engine full-gpu --frames-dir /tmp/frames/ --interval 5 --output /tmp/ocr.json
    python ocr_gpu_service_v3.py --info
    python ocr_gpu_service_v3.py --engine full-gpu --benchmark --runs 30
"""

import os, sys, json, time, argparse, logging
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.resolve()
ONNX_DET_MODEL = Path(os.environ.get("OCR_DET_MODEL", str(PROJECT_ROOT / "models" / "ppocrv5_det.onnx")))
ONNX_REC_MODEL = Path(os.environ.get("OCR_REC_MODEL", str(PROJECT_ROOT / "models" / "ppocrv5_rec.onnx")))
CHAR_YML = Path.home() / ".paddlex" / "official_models" / "PP-OCRv5_server_rec" / "inference.yml"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ocr_gpu_v3")


def load_char_dict():
    import yaml
    if CHAR_YML.exists():
        with open(CHAR_YML, "r") as f:
            cfg = yaml.safe_load(f)
        char_dict = cfg.get("PostProcess", {}).get("character_dict", [])
        if char_dict:
            return ["<blank>"] + char_dict + [" "];
    raise FileNotFoundError("字符表未找到: " + str(CHAR_YML))


def ctc_greedy_decode(pred, char_list):
    results = []
    for b in range(pred.shape[0]):
        idx_seq = np.argmax(pred[b], axis=-1)
        prev, chars = -1, []
        for idx in idx_seq:
            if idx == 0 or idx == prev: prev = idx; continue
            prev = idx
            if 1 <= idx < len(char_list): chars.append(char_list[idx])
        results.append("".join(chars))
    return results


def rec_resize(img, img_h=48, img_w=320):
    h, w = img.shape[:2]
    ratio = w / h
    target_w = min(img_w, int(img_h * ratio))
    pil = Image.fromarray(img).resize((target_w, img_h), Image.BILINEAR)
    padded = Image.new("RGB", (img_w, img_h), (127, 127, 127))
    padded.paste(pil, (0, 0))
    return np.array(padded)


def det_postprocess(heatmap, src_h, src_w, thresh=0.3):
    """det 后处理：阈值 + 水平投影分割文字行"""
    binary = (heatmap > thresh).astype(np.uint8)
    row_sum = binary.sum(axis=1)
    row_thresh = max(1, heatmap.shape[1] * 0.01)
    text_rows = row_sum > row_thresh
    regions = []
    in_text, start = False, 0
    for i in range(len(text_rows)):
        if text_rows[i] and not in_text: start = i; in_text = True
        elif not text_rows[i] and in_text: regions.append((start, i)); in_text = False
    if in_text: regions.append((start, len(text_rows)))
    merged = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < heatmap.shape[0] * 0.03:
            merged[-1] = (merged[-1][0], r[1])
        else: merged.append(r)
    scale_x, scale_y = src_w / heatmap.shape[1], src_h / heatmap.shape[0]
    bboxes = []
    for y_start, y_end in merged:
        sub = binary[y_start:y_end, :]
        col_sum = sub.sum(axis=0)
        col_thresh = max(1, (y_end - y_start) * 0.01)
        text_cols = col_sum > col_thresh
        if not text_cols.any(): continue
        x_start, x_end = int(np.argmax(text_cols)), int(len(col_sum) - np.argmax(col_sum[::-1]))
        rx1 = max(0, int(x_start * scale_x) - 2)
        ry1 = max(0, int(y_start * scale_y) - 2)
        rx2 = min(src_w, int(x_end * scale_x) + 2)
        ry2 = min(src_h, int(y_end * scale_y) + 2)
        if rx2 - rx1 >= 8 and ry2 - ry1 >= 8:
            bboxes.append((rx1, ry1, rx2, ry2))
    return bboxes


class FullGPUOCREngine:
    """
    全加速引擎: ONNX det (GPU) + ONNX rec (CPU)
    PP-OCRv5 rec 在 OpenVINO GPU 上输出异常，rec 必须用 CPU
    """

    def __init__(self, device="GPU"):
        self.device = device
        self._det_sess = None
        self._rec_sess = None
        self._char_list = None

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *exc):
        self.stop(); return False

    def start(self):
        import onnxruntime as ort
        available = ort.get_available_providers()
        logger.info("ORT providers: %s" % available)

        # det 用 GPU
        if self.device == "GPU" and "OpenVINOExecutionProvider" in available:
            det_providers = [("OpenVINOExecutionProvider", {"device_type": "GPU"}), "CPUExecutionProvider"]
        else:
            det_providers = ["CPUExecutionProvider"]

        # rec 用 CPU（GPU 上输出异常）
        rec_providers = ["CPUExecutionProvider"]

        logger.info("加载 det 模型: %s (GPU)" % ONNX_DET_MODEL)
        self._det_sess = ort.InferenceSession(str(ONNX_DET_MODEL), providers=det_providers)
        logger.info("  EP: %s" % self._det_sess.get_providers())

        logger.info("加载 rec 模型: %s (CPU)" % ONNX_REC_MODEL)
        self._rec_sess = ort.InferenceSession(str(ONNX_REC_MODEL), providers=rec_providers)
        logger.info("  EP: %s" % self._rec_sess.get_providers())

        self._char_list = load_char_dict()
        logger.info("字符表: %d 个字符" % len(self._char_list))

        # 预热
        dummy = np.random.randn(1, 3, 48, 320).astype(np.float32)
        for _ in range(3):
            self._rec_sess.run(None, {self._rec_sess.get_inputs()[0].name: dummy})
        logger.info("引擎就绪 (det=GPU, rec=CPU)")

    def stop(self):
        self._det_sess = None
        self._rec_sess = None
        self._char_list = None
        import gc; gc.collect()
        logger.info("引擎已停止")

    def recognize_frame(self, image_path):
        t0 = time.perf_counter()
        img = np.array(Image.open(image_path).convert("RGB"))
        h, w = img.shape[:2]

        # det (GPU)
        det_size = 640
        scale = det_size / max(h, w)
        new_h = max(32, int(h * scale) // 32 * 32)
        new_w = max(32, int(w * scale) // 32 * 32)
        pil_img = Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR)
        arr = np.array(pil_img).astype(np.float32) / 255.0
        tensor = arr.transpose(2, 0, 1)[np.newaxis, ...]
        det_out = self._det_sess.run(None, {self._det_sess.get_inputs()[0].name: tensor})
        heatmap = det_out[0][0, 0]

        bboxes = det_postprocess(heatmap, h, w)
        if not bboxes:
            return {"texts": [], "confidences": [], "elapsed_ms": 0}

        # rec (CPU)
        rec_inp = self._rec_sess.get_inputs()[0]
        all_texts = []
        for x1, y1, x2, y2 in bboxes:
            crop = img[y1:y2, x1:x2]
            resized = rec_resize(crop)
            rec_tensor = resized.astype(np.float32) / 255.0
            rec_tensor = rec_tensor.transpose(2, 0, 1)[np.newaxis, ...]
            rec_out = self._rec_sess.run(None, {rec_inp.name: rec_tensor})
            decoded = ctc_greedy_decode(rec_out[0], self._char_list)
            if decoded and decoded[0]:
                all_texts.append(decoded[0])

        elapsed = (time.perf_counter() - t0) * 1000
        return {"texts": all_texts, "confidences": [], "elapsed_ms": elapsed}


class HybridOCREngine:
    """混合引擎: PaddleOCR det + ONNX rec (CPU)"""

    def __init__(self, device="GPU"):
        self.device = device
        self._rec_sess = None
        self._char_list = None
        self._paddle_ocr = None

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *exc):
        self.stop(); return False

    def start(self):
        import onnxruntime as ort
        from paddleocr import PaddleOCR
        self._paddle_ocr = PaddleOCR(lang="ch", use_doc_orientation_classify=False, use_doc_unwarping=False)
        self._rec_sess = ort.InferenceSession(str(ONNX_REC_MODEL), providers=["CPUExecutionProvider"])
        self._char_list = load_char_dict()
        dummy = np.random.randn(1, 3, 48, 320).astype(np.float32)
        for _ in range(3):
            self._rec_sess.run(None, {self._rec_sess.get_inputs()[0].name: dummy})
        logger.info("引擎就绪 (PaddleOCR det + ONNX rec CPU)")

    def stop(self):
        self._rec_sess = None; self._char_list = None; self._paddle_ocr = None
        import gc; gc.collect()

    def recognize_frame(self, image_path):
        t0 = time.perf_counter()
        result = self._paddle_ocr.predict(image_path)
        if not result:
            return {"texts": [], "confidences": [], "elapsed_ms": 0}
        det_data = result[0]
        dt_polys = det_data.get("dt_polys", [])
        if not dt_polys:
            return {"texts": [], "confidences": [], "elapsed_ms": 0}
        img = np.array(Image.open(image_path).convert("RGB"))
        h, w = img.shape[:2]
        rec_inp = self._rec_sess.get_inputs()[0]
        all_texts = []
        for poly in dt_polys:
            xs, ys = poly[:, 0], poly[:, 1]
            x1, y1 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
            x2, y2 = min(w, int(xs.max()) + 2), min(h, int(ys.max()) + 2)
            if x2 - x1 < 8 or y2 - y1 < 8: continue
            crop = img[y1:y2, x1:x2]
            resized = rec_resize(crop)
            rec_tensor = resized.astype(np.float32) / 255.0
            rec_tensor = rec_tensor.transpose(2, 0, 1)[np.newaxis, ...]
            rec_out = self._rec_sess.run(None, {rec_inp.name: rec_tensor})
            decoded = ctc_greedy_decode(rec_out[0], self._char_list)
            if decoded and decoded[0]:
                all_texts.append(decoded[0])
        elapsed = (time.perf_counter() - t0) * 1000
        return {"texts": all_texts, "confidences": [], "elapsed_ms": elapsed}


class PaddleOCREngine:
    """纯 PaddleOCR (CPU 基准)"""
    def __init__(self, device=None):
        self._ocr = None

    def __enter__(self):
        from paddleocr import PaddleOCR
        self._ocr = PaddleOCR(lang="ch", use_doc_orientation_classify=False, use_doc_unwarping=False)
        return self

    def __exit__(self, *exc):
        self._ocr = None; return False

    def recognize_frame(self, image_path):
        t0 = time.perf_counter()
        raw_list = self._ocr.predict(image_path)
        texts = []
        if raw_list:
            for ocr_res in raw_list:
                data = getattr(ocr_res, "json", None)
                if data and isinstance(data, dict):
                    rec_texts = data.get("res", {}).get("rec_texts", []) or []
                else:
                    rec_texts = getattr(ocr_res, "rec_texts", []) or []
                texts.extend(rec_texts)
        elapsed = (time.perf_counter() - t0) * 1000
        return {"texts": texts, "confidences": [], "elapsed_ms": elapsed}


def cmd_info():
    import onnxruntime as ort
    print("ONNX Runtime: %s" % ort.__version__)
    print("Providers: %s" % ort.get_available_providers())
    ok = "OpenVINOExecutionProvider" in ort.get_available_providers()
    print("OpenVINO EP: %s" % ("yes" if ok else "no"))
    if ok:
        import openvino as ov
        core = ov.Core()
        print("OpenVINO: %s" % ov.__version__)
        for dev in core.available_devices:
            print("  %s: %s" % (dev, core.get_property(dev, "FULL_DEVICE_NAME")))
    print("\ndet 模型: %s %s" % ("yes" if ONNX_DET_MODEL.exists() else "no", ONNX_DET_MODEL))
    print("rec 模型: %s %s" % ("yes" if ONNX_REC_MODEL.exists() else "no", ONNX_REC_MODEL))
    print("字符表:   %s %s" % ("yes" if CHAR_YML.exists() else "no", CHAR_YML))


def cmd_benchmark(args):
    engine_map = {"full-gpu": FullGPUOCREngine, "openvino": HybridOCREngine, "paddle": PaddleOCREngine}
    engine_cls = engine_map.get(args.engine, PaddleOCREngine)
    engine_args = {"device": args.device} if args.engine != "paddle" else {}
    img_arr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(img_arr).save("/tmp/ocr_bench.png")
    with engine_cls(**engine_args) as engine:
        for _ in range(3): engine.recognize_frame("/tmp/ocr_bench.png")
        times = []
        for i in range(args.runs):
            r = engine.recognize_frame("/tmp/ocr_bench.png")
            times.append(r["elapsed_ms"])
        print("\n引擎: %s, 设备: %s" % (args.engine, args.device))
        print("结果 (%d 次):" % args.runs)
        print("  avg: %.1fms" % np.mean(times))
        print("  p50: %.1fms" % np.percentile(times, 50))
        print("  p95: %.1fms" % np.percentile(times, 95))


def cmd_recognize(args):
    if args.engine == "full-gpu" and ONNX_DET_MODEL.exists() and ONNX_REC_MODEL.exists():
        engine_cls = FullGPUOCREngine
    elif args.engine == "openvino" and ONNX_REC_MODEL.exists():
        engine_cls = HybridOCREngine
    else:
        if args.engine in ("full-gpu", "openvino"):
            logger.warning("ONNX 模型不存在，fallback 到 PaddleOCR")
        engine_cls = PaddleOCREngine
    engine_args = {"device": args.device} if args.engine != "paddle" else {}
    with engine_cls(**engine_args) as engine:
        if args.image:
            result = engine.recognize_frame(args.image)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.frames_dir:
            frames_dir = Path(args.frames_dir)
            image_files = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")) + list(frames_dir.glob("*.jpeg")))
            logger.info("找到 %d 帧" % len(image_files))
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
                    logger.info("进度: %d/%d (%.1f fps)" % (i + 1, total, fps))
            total_time = time.perf_counter() - t_start
            logger.info("完成: %d 帧, %.1fss, 平均 %.1f fps" % (total, total_time, total / total_time))
            if args.output:
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                logger.info("结果已保存: %s" % args.output)
            else:
                print(json.dumps(results, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="GPU OCR v3")
    parser.add_argument("--engine", choices=["full-gpu", "openvino", "paddle"], default="paddle")
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--image", help="单张图片路径")
    parser.add_argument("--frames-dir", help="帧图片目录")
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--output", help="输出 JSON 路径")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    if args.info: cmd_info()
    elif args.benchmark: cmd_benchmark(args)
    elif args.image or args.frames_dir: cmd_recognize(args)
    else: parser.print_help()


if __name__ == "__main__":
    main()
