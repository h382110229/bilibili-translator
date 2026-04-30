"""
OCR 云端模块 — 百度 OCR + OCR.space 双引擎
支持自动降级：主引擎失败时切换到备用引擎

百度 OCR: https://cloud.baidu.com/product/ocr (1000次/天免费，中文最强)
OCR.space: https://ocr.space/ocrapi (25000次/月免费，英文更好)
"""

import os
import time
import base64
import requests
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class OCREngineResult:
    """云端 OCR 单帧结果"""
    frame_path: str
    timestamp: float
    texts: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    engine: str = ""  # 使用的引擎名称

    @property
    def text(self) -> str:
        return " ".join(self.texts)

    @property
    def avg_confidence(self) -> float:
        if not self.confidences:
            return 0.0
        return sum(self.confidences) / len(self.confidences)


class BaiduOCR:
    """百度 OCR API 封装
    
    支持两种模式：
    - ppocr_v5: PPOCR-v5（免费，1000次/月，中文强）
    - general_basic / accurate_basic: 通用文字识别（需付费开通）
    """

    # 接口地址
    URL_GENERAL = "https://aip.baidubce.com/rest/2.0/ocr/v1/general_basic"
    URL_ACCURATE = "https://aip.baidubce.com/rest/2.0/ocr/v1/accurate_basic"
    URL_PP_OCRV5 = "https://aip.baidubce.com/rest/2.0/ocr/v1/pp_ocrv5"

    def __init__(self, api_key: str, secret_key: str, use_accurate: bool = False, use_ppocr_v5: bool = True):
        """
        Args:
            api_key: 百度 API Key
            secret_key: 百度 Secret Key
            use_accurate: 是否使用高精度模式（仅限通用文字识别）
            use_ppocr_v5: 是否使用 PPOCR-v5（免费，推荐）
        """
        self.api_key = api_key
        self.secret_key = secret_key
        self.use_accurate = use_accurate
        self.use_ppocr_v5 = use_ppocr_v5
        self._access_token = None
        self._token_expire = 0

    def _get_access_token(self) -> str:
        """获取 access_token（自动缓存，30天有效）"""
        if self._access_token and time.time() < self._token_expire:
            return self._access_token

        url = "https://aip.baidubce.com/oauth/2.0/token"
        params = {
            "grant_type": "client_credentials",
            "client_id": self.api_key,
            "client_secret": self.secret_key,
        }
        resp = requests.post(url, params=params, timeout=10)
        data = resp.json()

        if "access_token" not in data:
            raise RuntimeError(f"百度 OCR 获取 token 失败: {data}")

        self._access_token = data["access_token"]
        self._token_expire = time.time() + data.get("expires_in", 2592000) - 3600
        return self._access_token

    def recognize(self, image_path: str) -> tuple[list[str], list[float]]:
        """
        识别单张图片

        Returns:
            (texts, confidences) 列表
        """
        token = self._get_access_token()

        with open(image_path, "rb") as f:
            img_data = base64.b64encode(f.read()).decode("utf-8")

        # PPOCR-v5 模式（免费）
        if self.use_ppocr_v5:
            url = self.URL_PP_OCRV5 + f"?access_token={token}"
            data = {
                "image": img_data,
                "language_type": "CHN_ENG",
            }
        else:
            # 通用文字识别模式（需付费开通）
            url = (self.URL_ACCURATE if self.use_accurate else self.URL_GENERAL) + f"?access_token={token}"
            data = {
                "image": img_data,
                "language_type": "CHN_ENG",
            }

        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        resp = requests.post(url, data=data, headers=headers, timeout=30)
        result = resp.json()

        if "error_code" in result:
            raise RuntimeError(f"百度 OCR 错误 {result['error_code']}: {result.get('error_msg', '')}")

        texts = []
        confidences = []
        # PPOCR-v5 返回格式: page_result[0].lines 和 page_result[0].probability
        page_results = result.get("page_result", [])
        if page_results:
            page = page_results[0]
            lines = page.get("lines", [])
            probs = page.get("probability", [])
            for i, line in enumerate(lines):
                if line.strip():
                    texts.append(line.strip())
                    conf = probs[i] if i < len(probs) else 1.0
                    confidences.append(conf)
        # 兼容旧格式 words_result
        elif "words_result" in result:
            for item in result["words_result"]:
                texts.append(item["words"])
                if isinstance(item.get("probability"), dict):
                    conf = item["probability"].get("average", 1.0)
                elif "confidence" in item:
                    conf = item["confidence"] / 100.0
                else:
                    conf = 1.0
                confidences.append(conf)

        return texts, confidences


class OCRSpace:
    """OCR.space API 封装"""

    URL = "https://api.ocr.space/parse/image"

    def __init__(self, api_key: str = "helloworld"):
        """
        Args:
            api_key: OCR.space API Key（默认 helloworld 为演示 key，有频率限制）
        """
        self.api_key = api_key

    def recognize(self, image_path: str) -> tuple[list[str], list[float]]:
        """
        识别单张图片

        Returns:
            (texts, confidences) 列表
        """
        with open(image_path, "rb") as f:
            resp = requests.post(
                self.URL,
                files={"image": f},
                data={
                    "apikey": self.api_key,
                    "language": "chs",  # 中文简体
                    "isOverlayRequired": False,
                    "OCREngine": 2,  # Engine 2 = 更好的质量
                },
                timeout=30,
            )

        result = resp.json()

        if result.get("IsErroredOnProcessing"):
            raise RuntimeError(f"OCR.space 错误: {result.get('ErrorMessage', '未知错误')}")

        texts = []
        confidences = []
        parsed = result.get("ParsedResults", [])
        for item in parsed:
            text = item.get("ParsedText", "").strip()
            if text:
                texts.append(text)
                confidences.append(0.9)  # OCR.space 不返回单字置信度，设默认值

        return texts, confidences


class CloudOCRProcessor:
    """云端 OCR 处理器 — 主备双引擎自动降级"""

    def __init__(
        self,
        # 百度 OCR
        baidu_api_key: str = "",
        baidu_secret_key: str = "",
        baidu_use_accurate: bool = False,
        # OCR.space
        ocrspace_api_key: str = "helloworld",
        # 配置
        primary_engine: str = "baidu",
        confidence_threshold: float = 0.3,
    ):
        """
        Args:
            baidu_api_key: 百度 API Key
            baidu_secret_key: 百度 Secret Key
            baidu_use_accurate: 百度是否使用高精度模式
            ocrspace_api_key: OCR.space API Key
            primary_engine: 主引擎 (baidu / ocrspace)
            confidence_threshold: 置信度阈值
        """
        self.primary_engine = primary_engine
        self.confidence_threshold = confidence_threshold

        # 初始化引擎
        self.baidu = None
        self.ocrspace = None

        if baidu_api_key and baidu_secret_key:
            self.baidu = BaiduOCR(baidu_api_key, baidu_secret_key, baidu_use_accurate)
            print(f"[CloudOCR] 百度 OCR 已初始化 (accurate={baidu_use_accurate})")

        if ocrspace_api_key:
            self.ocrspace = OCRSpace(ocrspace_api_key)
            print(f"[CloudOCR] OCR.space 已初始化")

        if not self.baidu and not self.ocrspace:
            raise RuntimeError(
                "至少需要配置一个 OCR 引擎\n"
                "百度 OCR: https://cloud.baidu.com/product/ocr\n"
                "OCR.space: https://ocr.space/ocrapi"
            )

        print(f"[CloudOCR] 主引擎: {primary_engine}")

    def recognize_frame(
        self,
        image_path: str,
        timestamp: float = 0.0,
    ) -> OCREngineResult:
        """
        识别单帧图片（主引擎失败时自动降级到备用引擎）

        Returns:
            OCREngineResult
        """
        result = OCREngineResult(
            frame_path=image_path,
            timestamp=timestamp,
        )

        # 确定尝试顺序
        engines = []
        if self.primary_engine == "baidu" and self.baidu:
            engines.append(("baidu", self.baidu))
            if self.ocrspace:
                engines.append(("ocrspace", self.ocrspace))
        elif self.primary_engine == "ocrspace" and self.ocrspace:
            engines.append(("ocrspace", self.ocrspace))
            if self.baidu:
                engines.append(("baidu", self.baidu))
        else:
            # 主引擎不可用，用备用的
            if self.baidu:
                engines.append(("baidu", self.baidu))
            if self.ocrspace:
                engines.append(("ocrspace", self.ocrspace))

        for name, engine in engines:
            try:
                texts, confidences = engine.recognize(image_path)
                for text, conf in zip(texts, confidences):
                    if conf >= self.confidence_threshold:
                        result.texts.append(text)
                        result.confidences.append(conf)
                result.engine = name
                return result
            except Exception as e:
                print(f"[CloudOCR] {name} 识别失败: {e}，{'尝试备用引擎...' if name == self.primary_engine else ''}")
                continue

        result.engine = "failed"
        return result

    def recognize_frames(
        self,
        frame_paths: list[str],
        interval: int = 5,
        confidence_threshold: float = 0.3,
        skip_empty: bool = True,
        max_workers: int = 5,
    ) -> list[OCREngineResult]:
        """
        批量识别多帧图片（并发处理）

        Args:
            frame_paths: 图片文件路径列表
            interval: 帧间隔（秒），用于计算时间戳
            confidence_threshold: 置信度阈值
            skip_empty: 是否跳过无文字结果的帧
            max_workers: 并发线程数（默认5，百度OCR免费QPS=2，不宜过高）

        Returns:
            OCREngineResult 列表
        """
        import concurrent.futures

        self.confidence_threshold = confidence_threshold
        total = len(frame_paths)
        results = [None] * total  # 预分配保持顺序

        def _process_frame(idx_path):
            i, path = idx_path
            timestamp = i * interval
            result = self.recognize_frame(path, timestamp)
            return i, result

        print(f"[CloudOCR] 开始批量识别: {total} 帧, 并发={max_workers}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_frame, (i, p)): i
                for i, p in enumerate(frame_paths)
            }
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                i, result = future.result()
                results[i] = result
                completed += 1
                if completed % 50 == 0 or completed == total:
                    print(f"[CloudOCR] 进度: {completed}/{total}")

        # 过滤空结果
        if skip_empty:
            output = [r for r in results if r is not None and r.texts]
        else:
            output = [r for r in results if r is not None]

        engines_used = set(r.engine for r in output)
        print(f"[CloudOCR] 批量识别完成: {len(output)}/{total} 帧有文字, 使用引擎: {engines_used}")
        return output
