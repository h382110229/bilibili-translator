#!/usr/bin/env python3
"""
B站视频AI转译系统 - 主入口
================================

用法:
    # 从URL下载并转译（B站/YouTube等）
    python3 pipeline.py --url <视频URL> [--output <输出目录>] [--language zh]

    # 转译本地视频文件
    python3 pipeline.py --video <视频文件路径> [--output <输出目录>] [--language zh]

流程:
    1. URL → 下载视频 (B站API / yt-dlp)
    2. 视频 → 音频提取 (FFmpeg)
    3. 音频 → 文字转译 (whisper-cli ASR)
    4. 视频 → 帧提取 (FFmpeg) → 文字识别 (PaddleOCR)
    5. ASR + OCR 合并，生成完整字幕
    6. 输出 SRT / JSON / Markdown

依赖:
    - whisper-cli (brew install whisper-cpp)
    - ffmpeg (brew install ffmpeg)
    - Python 3.10+ (venv310)
    - PaddleOCR (pip install paddleocr paddlepaddle)
    - yt-dlp (pip install yt-dlp，用于非B站视频)
"""

import argparse
import subprocess
import sys
import os
import sys
import json
from pathlib import Path

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from audio_processor import AudioProcessor
from transcribe import WhisperTranslator
from video_frame_extractor import VideoFrameExtractor
from ocr_processor import OCRProcessor
from bilibili_downloader import UniversalDownloader, BilibiliDownloader

# 云端模块（可选依赖）
CLOUD_ASR_AVAILABLE = False
CLOUD_OCR_AVAILABLE = False
GEMINI_ASR_AVAILABLE = False
try:
    from asr_cloud import GroqASR
    CLOUD_ASR_AVAILABLE = True
except ImportError:
    pass
try:
    from asr_gemini import GeminiASR
    GEMINI_ASR_AVAILABLE = True
except ImportError:
    pass
try:
    from ocr_cloud import CloudOCRProcessor
    CLOUD_OCR_AVAILABLE = True
except ImportError:
    pass

# 本地翻译模块（可选依赖）
LOCAL_TRANSLATOR_AVAILABLE = False
try:
    from translator_local import LocalTranslator
    LOCAL_TRANSLATOR_AVAILABLE = True
except ImportError:
    pass

# LLM 结构化模块（可选依赖）
try:
    from llm_summarizer import LLMSummarizer, load_api_key_from_hermes_config
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
import urllib.request
import urllib.error


def fetch_bilibili_cc_subtitles(bv_id, cid, cookie=""):
    api_url = f"https://api.bilibili.com/x/player/v2?bvid={bv_id}&cid={cid}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Referer": f"https://www.bilibili.com/video/{bv_id}",
    }
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        subtitle_info = data.get("data", {}).get("subtitle", {})
        subtitles = subtitle_info.get("subtitles", [])
        lang_list = [s.get("lan_doc", s.get("lan", "?")) for s in subtitles]
        print(f"  [CC] found {len(subtitles)} subtitles: {lang_list}")
        return subtitles
    except Exception as e:
        print(f"  [CC] failed to get subtitles: {e}")
        return []


def download_bilibili_cc_content(subtitle_url, cookie=""):
    if subtitle_url.startswith("//"):
        subtitle_url = "https:" + subtitle_url
    elif not subtitle_url.startswith("http"):
        subtitle_url = "https://api.bilibili.com/x/player/v2?subtitle_url=" + subtitle_url
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    }
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(subtitle_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "body" in data:
            body = data["body"]
        elif "data" in data and "body" in data.get("data", {}):
            body = data["data"]["body"]
        else:
            body = data
        if isinstance(body, list):
            return body
        return []
    except Exception as e:
        print(f"  [CC] failed to download content: {e}")
        return []


def cc_subtitles_to_segments(cc_body):
    segments = []
    for item in cc_body:
        segments.append({
            "start": item.get("from", 0.0),
            "end": item.get("to", 0.0),
            "text": item.get("content", ""),
        })
    return segments


def merge_cc_and_asr(cc_segments, asr_segments):
    if not cc_segments:
        return asr_segments
    if not asr_segments:
        return cc_segments
    cc_segments = sorted(cc_segments, key=lambda x: x["start"])
    asr_segments = sorted(asr_segments, key=lambda x: x["start"])
    merged = []
    cc_idx = 0
    asr_idx = 0
    while cc_idx < len(cc_segments) or asr_idx < len(asr_segments):
        if cc_idx >= len(cc_segments):
            merged.extend(asr_segments[asr_idx:])
            break
        if asr_idx >= len(asr_segments):
            merged.extend(cc_segments[cc_idx:])
            break
        cc = cc_segments[cc_idx]
        asr = asr_segments[asr_idx]
        if asr["start"] < cc["end"] and asr["end"] > cc["start"]:
            merged.append(cc)
            if asr["end"] <= cc["end"]:
                asr_idx += 1
            else:
                cc_idx += 1
        elif cc["start"] < asr["start"]:
            merged.append(cc)
            cc_idx += 1
        else:
            merged.append(asr)
            asr_idx += 1
    merged.sort(key=lambda x: x["start"])
    return merged




def download_video(
    url: str,
    output_dir: str = "downloads",
    quality: int = 32,
    cookie: str = "",
    all_pages: bool = True,
) -> tuple[str, 'VideoInfo']:
    """
    下载视频（B站用API，其他用yt-dlp）

    Returns:
        (本地文件路径, VideoInfo)
    """
    downloader = UniversalDownloader(quality=quality, cookie=cookie or os.environ.get("BILIBILI_COOKIE", ""))
    video_dir = os.path.join(output_dir, "videos")
    return downloader.download(url, video_dir, all_pages=all_pages)


def video_to_subtitles(
    video_path: str = None,
    url: str = None,
    model_path: str = None,
    output_dir: str = "output",
    language: str = "zh",
    threads: int = 4,
    # ASR 配置
    asr_provider: str = "local",
    groq_api_key: str = "",
    groq_model: str = "large-v3",
    gemini_api_key: str = "",
    gemini_model: str = "3.1-flash-lite",
    # OCR 配置
    ocr_enabled: bool = True,
    ocr_provider: str = "local",
    ocr_interval: int = 5,
    ocr_confidence: float = 0.5,
    ocr_lang: str = "ch",
    ocr_model_type: str = "server",
    ocr_engine: str = "paddle",
    baidu_api_key: str = "",
    baidu_secret_key: str = "",
    ocrspace_api_key: str = "helloworld",
    # 通用
    quality: int = 32,
    keep_video: bool = False,
    llm_enabled: bool = True,
    llm_api_key: str = None,
    bilibili_cookie: str = "",
    all_pages: bool = True,
    # 翻译配置
    translate_enabled: bool = False,
    translate_batch_size: int = 15,
    translate_lang: str = "en",
) -> dict:
    """
    视频转字幕完整流程（ASR + OCR）

    支持两种输入:
        - video_path: 本地视频文件路径
        - url: 视频URL（B站/YouTube等，自动下载）

    Args:
        video_path: 本地视频文件路径
        url: 视频URL（与video_path二选一）
        model_path: whisper 模型路径
        output_dir: 输出目录
        language: ASR语言
        threads: CPU线程数
        ocr_enabled: 是否启用OCR
        ocr_interval: OCR帧提取间隔（秒）
        ocr_confidence: OCR置信度阈值
        ocr_lang: OCR语言
        quality: 视频画质 (16=360P, 32=480P, 64=720P, 80=1080P)
        keep_video: 是否保留下载的视频文件

    Returns:
        转译结果字典
    """
    os.makedirs(output_dir, exist_ok=True)

    video_info = None

    # Step 0: 如果提供了URL，先下载视频
    if url:
        print("=" * 60)
        print(f"B站视频AI转译系统 (URL → 下载 → ASR + OCR)")
        print(f"URL: {url}")
        print("=" * 60)
        print("\n[0/6] 下载视频...")

        video_path, video_info = download_video(url, output_dir, quality, cookie=bilibili_cookie, all_pages=all_pages)
        print(f"\n  视频已保存: {video_path}")
    elif video_path:
        print("=" * 60)
        print(f"B站视频AI转译系统 (ASR + OCR)")
        print(f"输入: {video_path}")
        print("=" * 60)
    else:
        raise ValueError("请提供 --video 或 --url 参数")

    video_name = Path(video_path).stem

    # Fetch CC subtitles (Bilibili only)
    cc_segments = []
    if url and "bilibili" in url:
        try:
            from bilibili_downloader import BilibiliDownloader
            bv_id = BilibiliDownloader.extract_bv_id(url)
            if bv_id:
                info = BilibiliDownloader().get_video_info(url)
                cc_subs = fetch_bilibili_cc_subtitles(bv_id, info.cid, cookie=bilibili_cookie)
                zh_sub = None
                for s in cc_subs:
                    if "zh" in s.get("lan", ""):
                        zh_sub = s
                        break
                if not zh_sub and cc_subs:
                    zh_sub = cc_subs[0]
                if zh_sub:
                    cc_body = download_bilibili_cc_content(zh_sub.get("subtitle_url", ""), cookie=bilibili_cookie)
                    cc_segments = cc_subtitles_to_segments(cc_body)
                    print(f"  [CC] loaded {len(cc_segments)} segments")
        except Exception as e:
            print(f"  [CC] subtitle fetch failed: {e}")

    # Step 1: 初始化
    print("\n[1/6] 初始化组件...")
    processor = AudioProcessor()

    # ASR 初始化（本地 or 云端）
    translator = None
    asr_provider_label = asr_provider
    if asr_provider == "cloud":
        if not CLOUD_ASR_AVAILABLE:
            print("  ⚠️ 云端 ASR 模块不可用（缺少 openai SDK），降级到本地")
            asr_provider_label = "local"
        elif not groq_api_key:
            print("  ⚠️ 未提供 Groq API Key，降级到本地")
            asr_provider_label = "local"

    if asr_provider == "cloud" and CLOUD_ASR_AVAILABLE and groq_api_key:
        translator = GroqASR(
            api_key=groq_api_key,
            model=groq_model,
            language=language,
        )
        asr_provider_label = "cloud (Groq)"
    elif asr_provider == "gemini":
        if not GEMINI_ASR_AVAILABLE:
            print("  warning: Gemini ASR module not available, falling back to local")
            asr_provider_label = "local"
        elif not gemini_api_key:
            print("  warning: No Gemini API Key provided, falling back to local")
            asr_provider_label = "local"
        else:
            translator = GeminiASR(
                api_key=gemini_api_key,
                model=gemini_model,
                language=language,
            )
            asr_provider_label = f"cloud (Gemini {gemini_model})"
    else:
        if model_path is None:
            default_model = os.path.join(os.path.dirname(__file__), "models", "ggml-base.bin")
            model_path = default_model if os.path.exists(default_model) else "ggml-base.bin"
        translator = WhisperTranslator(
            model_path=model_path,
            language=language,
            threads=threads,
        )
        asr_provider_label = f"local ({os.path.basename(model_path)})"

    # OCR 初始化（本地 or 云端）
    frame_extractor = None
    ocr_processor = None
    ocr_provider_label = "disabled"
    if ocr_enabled:
        frame_extractor = VideoFrameExtractor()

        if ocr_provider == "cloud":
            if not CLOUD_OCR_AVAILABLE:
                print("  ⚠️ 云端 OCR 模块不可用，降级到本地")
                ocr_provider = "local"

        if ocr_provider == "cloud" and CLOUD_OCR_AVAILABLE:
            try:
                ocr_processor = CloudOCRProcessor(
                    baidu_api_key=baidu_api_key,
                    baidu_secret_key=baidu_secret_key,
                    ocrspace_api_key=ocrspace_api_key,
                    primary_engine="baidu" if baidu_api_key else "ocrspace",
                    confidence_threshold=ocr_confidence,
                )
                ocr_provider_label = f"cloud ({'baidu' if baidu_api_key else 'ocrspace'})"
            except RuntimeError as e:
                print(f"  ⚠️ 云端 OCR 初始化失败: {e}，降级到本地")
                ocr_processor = OCRProcessor(lang=ocr_lang, model_type=ocr_model_type)
                ocr_provider_label = f"local ({ocr_model_type})"
        elif ocr_engine == "openvino-gpu":
            # GPU 加速 OCR：不在这里初始化，Step 4 中通过子进程调用
            ocr_processor = None
            ocr_provider_label = "openvino-gpu (GPU加速, 按需启停)"
        else:
            ocr_processor = OCRProcessor(lang=ocr_lang, model_type=ocr_model_type)
            ocr_provider_label = f"local ({ocr_model_type})"

    print(f"  ASR: {asr_provider_label}")
    print(f"  OCR: {ocr_provider_label}")

    # Step 2: 提取音频
    print("\n[2/6] 提取音频...")
    audio_path = os.path.join(output_dir, f"{video_name}.wav")
    processor.extract_audio(video_path, audio_path)

    # Step 3: ASR 语音转文字
    print("\n[3/6] 语音转文字 (ASR)...")
    md_path = os.path.join(output_dir, f"{video_name}_transcription.md")
    asr_result = translator.transcribe(audio_path, output_path=md_path)

    # Step 3.2: merge CC + ASR
    if cc_segments:
        print("\n  Merging CC subtitles + ASR...")
        merged_count = len(asr_result["segments"])
        asr_result["segments"] = merge_cc_and_asr(cc_segments, asr_result["segments"])
        asr_result["text"] = "\n".join(s["text"] for s in asr_result["segments"])
        print(f"  CC({len(cc_segments)}) + ASR({merged_count}) = {len(asr_result[segments])} segments")

    # Step 3.5: 本地翻译（可选，按需启动 Gemma 4）
    translated_segments = None
    if translate_enabled:
        if LOCAL_TRANSLATOR_AVAILABLE:
            print("\n[3.5/6] 本地 LLM 翻译 (Gemma 4 E4B)...")
            try:
                local_translator = LocalTranslator(auto_start=True)
                translated_segments = local_translator.translate_segments(
                    asr_result["segments"],
                    batch_size=translate_batch_size,
                    target_lang=translate_lang,
                )
                # 保存翻译结果
                trans_md_path = os.path.join(output_dir, f"{video_name}_translated.md")
                with open(trans_md_path, "w", encoding="utf-8") as _tf:
                    _tf.write(f"# {video_name} - 翻译结果\n\n")
                    _tf.write(f"- 目标语言: {translate_lang}\n")
                    _tf.write(f"- 片段数: {len(translated_segments)}\n\n")
                    _tf.write("| 时间 | 原文 | 译文 |\n")
                    _tf.write("|------|------|------|\n")
                    for _seg in translated_segments:
                        _ts = _format_time(_seg["start"])
                        _tf.write(f"| {_ts} | {_seg.get('text','')} | {_seg.get('translated_text','')} |\n")
                print(f"  ✅ 翻译结果已保存: {trans_md_path}")
            except Exception as e:
                print(f"  ⚠️ 翻译失败: {e}（不影响其他步骤）")
                translated_segments = None
        else:
            print("  ⚠️ translator_local 模块不可用，跳过翻译")

    # Step 4: OCR 视频帧文字识别
    ocr_results = []
    merged_segments = asr_result["segments"]

    if ocr_enabled:
        print("\n[4/6] 视频帧文字识别 (OCR)...")

        # 4a: 提取视频帧
        frames_dir = os.path.join(output_dir, "frames")
        frames = frame_extractor.extract_frames(
            video_path, frames_dir, interval=ocr_interval
        )

        if frames:
            # 4b: OCR 识别
            if ocr_processor is None and ocr_engine == "openvino-gpu":
                # GPU 加速 OCR：通过独立子进程调用，任务结束后自动释放 GPU
                print("  启动 GPU OCR 子进程（ONNX Runtime + OpenVINO EP）...")
                ocr_output_json = os.path.join(output_dir, "_ocr_gpu_results.json")
                gpu_service_script = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "ocr_gpu_service_v3.py"
                )
                cmd = [
                    sys.executable, gpu_service_script,
                    "--engine", "full-gpu",
                    "--device", "GPU",
                    "--frames-dir", frames_dir,
                    "--interval", str(ocr_interval),
                    "--output", ocr_output_json,
                ]
                print(f"  命令: {' '.join(cmd)}")
                t_gpu = time.time()
                proc = subprocess.run(cmd, capture_output=True, text=True)
                gpu_elapsed = time.time() - t_gpu
                if proc.returncode != 0:
                    print(f"  ⚠️ GPU OCR 失败 (rc={proc.returncode}), fallback 到 PaddleOCR")
                    print(f"  stderr: {proc.stderr[-500:]}")
                    _fallback_ocr = OCRProcessor(lang=ocr_lang, model_type=ocr_model_type)
                    ocr_results = _fallback_ocr.recognize_frames(
                        frames, interval=ocr_interval,
                        confidence_threshold=ocr_confidence, skip_empty=True,
                    )
                else:
                    print(f"  GPU OCR 完成: {gpu_elapsed:.1f}s")
                    # 加载 GPU OCR 结果并转换为 OCRResult 对象
                    if os.path.exists(ocr_output_json):
                        with open(ocr_output_json, "r", encoding="utf-8") as _jf:
                            _gpu_data = json.load(_jf)
                        for _gr in _gpu_data:
                            _ocr_res = OCRResult(
                                frame_path=_gr.get("path", ""),
                                timestamp=_gr.get("timestamp", 0),
                                texts=_gr.get("texts", []),
                                confidences=_gr.get("confidences", []),
                            )
                            ocr_results.append(_ocr_res)
                        print(f"  加载 GPU OCR 结果: {len(ocr_results)} 帧")
                    else:
                        print(f"  ⚠️ 结果文件不存在, fallback 到 PaddleOCR")
                        _fallback_ocr = OCRProcessor(lang=ocr_lang, model_type=ocr_model_type)
                        ocr_results = _fallback_ocr.recognize_frames(
                            frames, interval=ocr_interval,
                            confidence_threshold=ocr_confidence, skip_empty=True,
                        )
            else:
                # 本地/云端 OCR（原有逻辑）
                ocr_results = ocr_processor.recognize_frames(
                    frames,
                    interval=ocr_interval,
                    confidence_threshold=ocr_confidence,
                    skip_empty=True,
                )

            # 保存 OCR 结果
            ocr_md_path = os.path.join(output_dir, f"{video_name}_ocr.md")
            if ocr_provider == "cloud":
                _save_cloud_ocr_results(ocr_results, ocr_md_path)
            else:
                OCRProcessor.save_ocr_results(ocr_results, ocr_md_path)

            # 4c: 合并 ASR + OCR
            print("\n  合并 ASR + OCR 结果...")
            merged_segments = _merge_ocr_with_asr(
                ocr_results,
                asr_result["segments"],
                time_tolerance=ocr_interval,
            )
        else:
            print("  未提取到视频帧，跳过 OCR")
    else:
        print("\n[4/6] 跳过 OCR（已禁用）")

    # Step 5: 生成输出文件
    print("\n[5/6] 生成输出文件...")

    # SRT 字幕
    srt_path = os.path.join(output_dir, f"{video_name}.srt")
    generate_srt(merged_segments, srt_path)

    # JSON 结构化数据
    json_path = os.path.join(output_dir, f"{video_name}.json")
    structured_md_path = None  # 提前初始化，Step 6 可能不执行
    final_result = {
        "video": video_path,
        "url": url or "",
        "video_info": {
            "title": video_info.title if video_info else video_name,
            "uploader": video_info.uploader if video_info else "",
            "duration": video_info.duration if video_info else 0,
            "source": video_info.source if video_info else "local",
        },
        "language": language,
        "asr_text": asr_result["text"],
        "asr_segments_count": len(asr_result["segments"]),
        "ocr_frames_total": len(ocr_results),
        "ocr_texts_total": sum(len(r.texts) for r in ocr_results),
        "merged_segments_count": len(merged_segments),
        "structured_md": structured_md_path,
        "translated_segments": translated_segments,
        "segments": merged_segments
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=2)

    # Markdown 合并输出
    merged_md_path = os.path.join(output_dir, f"{video_name}_merged.md")
    title = video_info.title if video_info else video_name
    generate_merged_markdown(merged_segments, merged_md_path, title)

    # Step 6: LLM 结构化整理（可选）
    structured_md_path = None
    if llm_enabled and LLM_AVAILABLE:
        print("\n[6/6] LLM 结构化整理...")
        try:
            _api_key = llm_api_key or load_api_key_from_hermes_config()
            if _api_key:
                summarizer = LLMSummarizer(api_key=_api_key)
                video_title = video_info.title if video_info else ""
                video_meta = {
                    "title": video_title,
                    "uploader": video_info.uploader if video_info else "",
                    "duration": video_info.duration if video_info else 0,
                    "webpage_url": url or "",
                }
                structured_text = summarizer.structure_transcription(
                    raw_text=asr_result["text"],
                    video_title=video_title,
                    video_info=video_meta,
                )
                structured_md_path = os.path.join(output_dir, f"{video_name}_structured.md")
                summarizer.save_structured_markdown(
                    structured_text=structured_text,
                    output_path=structured_md_path,
                )
                print(f"  ✅ 结构化 Markdown: {structured_md_path}")
            else:
                print("  ⚠️ 未找到 LongCat API Key，跳过 LLM 结构化")
        except Exception as e:
            print(f"  ⚠️ LLM 结构化失败: {e}（不影响其他输出）")
    elif llm_enabled and not LLM_AVAILABLE:
        print("\n[6/6] 跳过 LLM 结构化（llm_summarizer 模块不可用）")
    else:
        print("\n[6/6] 跳过 LLM 结构化（已禁用）")

    # Step 7: 清理下载的视频（可选）
    if url and not keep_video and os.path.exists(video_path):
        print("\n[7/6] 清理临时视频文件...")
        os.remove(video_path)
        print(f"  已删除: {video_path}")
    else:
        print("\n[7/6] 完成")

    # 输出摘要
    print("\n" + "=" * 60)
    if video_info:
        print(f"标题: {video_info.title}")
        print(f"UP主: {video_info.uploader}")
    print("转译完成!")
    print(f"  ASR 转译:    {md_path}")
    if ocr_enabled and ocr_results:
        print(f"  OCR 结果:    {ocr_md_path}")
    print(f"  合并字幕:    {merged_md_path}")
    print(f"  SRT 字幕:    {srt_path}")
    print(f"  JSON:        {json_path}")
    if structured_md_path:
        print(f"  LLM 结构化:  {structured_md_path}")
    if translated_segments:
        trans_md_path = os.path.join(output_dir, f"{video_name}_translated.md")
        print(f"  翻译结果:    {trans_md_path}")
    print(f"  ASR 片段:    {len(asr_result['segments'])}")
    print(f"  OCR 帧数:    {len(ocr_results)}")
    print(f"  合并片段:    {len(merged_segments)}")
    print("=" * 60)

    return final_result


def _save_cloud_ocr_results(results: list, output_path: str):
    """保存云端 OCR 结果为 Markdown"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    lines = [
        "# OCR 识别结果 (云端)\n",
        f"- **总帧数**: {len(results)}\n",
        "## 逐帧识别\n",
    ]

    for i, r in enumerate(results):
        ts = r.timestamp
        m = int(ts // 60)
        s = int(ts % 60)
        lines.append(f"### 帧 {i+1} ({m:02d}:{s:02d}) - 置信度: {r.avg_confidence:.2f} [引擎: {r.engine}]")
        lines.append(f"![帧截图]({r.frame_path})\n")
        if r.texts:
            for j, (text, conf) in enumerate(zip(r.texts, r.confidences)):
                lines.append(f"- `{text}` (置信度: {conf:.2f})")
        else:
            lines.append("_未识别到文字_\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  OCR 结果已保存: {output_path}")


def _merge_ocr_with_asr(ocr_results: list, asr_segments: list[dict], time_tolerance: float = 2.0) -> list[dict]:
    """将 OCR 结果与 ASR 结果按时间轴合并（兼容云端和本地 OCR 结果格式）"""
    merged = []

    for ocr in ocr_results:
        ocr_time = ocr.timestamp
        ocr_text = ocr.text

        if not ocr_text:
            continue

        best_match = None
        best_distance = float("inf")

        for seg in asr_segments:
            seg_mid = (seg["start"] + seg["end"]) / 2
            distance = abs(ocr_time - seg_mid)
            if distance < best_distance and distance <= time_tolerance:
                best_distance = distance
                best_match = seg

        if best_match:
            merged.append({
                "start": best_match["start"],
                "end": best_match["end"],
                "text": best_match["text"],
                "ocr_text": ocr_text,
                "combined_text": f"{best_match['text']} [{ocr_text}]",
                "ocr_confidence": ocr.avg_confidence,
                "source": "asr+ocr",
            })
        else:
            merged.append({
                "start": ocr_time,
                "end": ocr_time + time_tolerance,
                "text": ocr_text,
                "ocr_text": ocr_text,
                "combined_text": f"[{ocr_text}]",
                "ocr_confidence": ocr.avg_confidence,
                "source": "ocr_only",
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
                "source": "asr_only",
            })

    merged.sort(key=lambda x: x["start"])
    print(f"  合并完成: {len(merged)} 个片段")
    return merged


def generate_srt(segments: list[dict], output_path: str):
    """生成 SRT 字幕文件"""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = _format_srt_time(seg["start"])
            end = _format_srt_time(seg["end"])
            text = seg.get("combined_text", seg["text"])
            f.write(f"{i}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")

    print(f"  SRT 已保存: {output_path}")


def generate_merged_markdown(segments: list[dict], output_path: str, video_name: str):
    """生成合并后的 Markdown"""
    lines = [
        f"# {video_name} - 转译结果\n",
        f"- **总片段数**: {len(segments)}\n",
        "## 合并字幕\n",
        "| 时间 | 来源 | 内容 |",
        "|------|------|------|"
    ]

    for seg in segments:
        start = _format_time(seg["start"])
        end = _format_time(seg["end"])
        source = seg.get("source", "asr")
        text = seg.get("combined_text", seg["text"])
        lines.append(f"| {start}-{end} | {source} | {text} |")

    lines.append("\n## 分段详情\n")
    for i, seg in enumerate(segments, 1):
        start = _format_time(seg["start"])
        end = _format_time(seg["end"])
        source = seg.get("source", "asr")
        lines.append(f"### 片段 {i} ({start} - {end}) [{source}]")
        lines.append(f"{seg.get('combined_text', seg['text'])}\n")
        if seg.get("ocr_text"):
            lines.append(f"- OCR 文字: `{seg['ocr_text']}`")
            lines.append(f"- OCR 置信度: {seg.get('ocr_confidence', 0):.2f}\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  Markdown 已保存: {output_path}")


def _format_srt_time(seconds: float) -> str:
    """格式化为 SRT 时间格式: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_time(seconds: float) -> str:
    """格式化为 MM:SS"""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B站视频AI转译系统 (ASR + OCR)")
    parser.add_argument("--video", help="本地视频文件路径")
    parser.add_argument("--url", help="视频URL（B站/YouTube等，自动下载）")
    parser.add_argument("--model", default="models/ggml-base.bin", help="whisper 模型路径")
    parser.add_argument("--output", default="output", help="输出目录")
    parser.add_argument("--language", default="zh", help="ASR 语言代码 (默认: zh)")
    parser.add_argument("--threads", type=int, default=4, help="CPU 线程数 (默认: 4)")
    parser.add_argument("--no-ocr", action="store_true", help="禁用 OCR")
    parser.add_argument("--ocr-interval", type=int, default=5, help="OCR 帧间隔秒数 (默认: 5)")
    parser.add_argument("--ocr-confidence", type=float, default=0.5, help="OCR 置信度阈值 (默认: 0.5)")
    parser.add_argument("--asr-provider", default="local", choices=["local", "cloud", "gemini"],
                        help="ASR 引擎: local=本地whisper-cli, cloud=云端Groq Whisper API (默认: local)")
    parser.add_argument("--groq-api-key", default=None, help="Groq API Key (云端ASR用，也可设环境变量 GROQ_API_KEY)")
    parser.add_argument("--groq-model", default="large-v3-turbo", choices=["large-v3", "large-v3-turbo"],
                        help="Groq Whisper 模型 (默认: large-v3-turbo)")
    parser.add_argument("--ocr-provider", default="local", choices=["local", "cloud"],
                        help="OCR 引擎: local=本地PaddleOCR, cloud=云端百度OCR+OCR.space (默认: local)")
    parser.add_argument("--baidu-api-key", default=None, help="百度 OCR API Key (云端OCR主引擎)")
    parser.add_argument("--baidu-secret-key", default=None, help="百度 OCR Secret Key (云端OCR主引擎)")
    parser.add_argument("--ocrspace-api-key", default="helloworld",
                        help="OCR.space API Key (云端OCR备用引擎, 默认helloworld)")
    parser.add_argument("--ocr-lang", default="ch", help="OCR 语言 (默认: ch, 本地OCR用)")
    parser.add_argument("--ocr-model", default="server", choices=["server", "mobile", "mobile-v4"],
                        help="本地OCR模型: server/mobile/mobile-v4 (默认: server, 本地OCR用)")
    parser.add_argument("--ocr-engine", default="paddle", choices=["paddle", "openvino-gpu"],
                        help="OCR 推理引擎: paddle=PaddleOCR原生(CPU), openvino-gpu=ONNX+OpenVINO GPU加速 (默认: paddle)")
    parser.add_argument("--quality", type=int, default=32, help="视频画质: 16=360P, 32=480P, 64=720P, 80=1080P (默认: 32)")
    parser.add_argument("--keep-video", action="store_true", help="保留下载的视频文件（默认删除）")
    parser.add_argument("--no-llm", action="store_true", help="禁用 LLM 结构化整理")
    parser.add_argument("--translate", action="store_true", help="启用本地 LLM 翻译（Gemma 4 E4B，按需启动）")
    parser.add_argument("--translate-batch-size", type=int, default=15, help="翻译批量大小 (默认: 15)")
    parser.add_argument("--translate-lang", default="en", help="翻译目标语言 (默认: en)")
    parser.add_argument("--llm-api-key", default=None, help="LongCat API Key（默认从 ~/.hermes/config.yaml 读取）")
    parser.add_argument("--gemini-api-key", default=None, help="Google AI Studio API Key (Gemini ASR)")
    parser.add_argument("--gemini-model", default="3.1-flash-lite", choices=["3.1-flash-lite", "3-flash"], help="Gemini ASR model")
    parser.add_argument("--bilibili-cookie", default=None, help="B站浏览器 Cookie（用于绕过412反爬，也可设环境变量 BILIBILI_COOKIE）")
    parser.add_argument("--all-pages", action="store_true", default=True, help="下载B站视频所有分P并合并（默认开启）")
    parser.add_argument("--single-page", action="store_true", help="仅下载单分P（忽略其他分P）")

    args = parser.parse_args()

    if not args.video and not args.url:
        parser.error("请提供 --video 或 --url 参数")

    # 路径处理
    model_path = os.path.expanduser(args.model)
    if not os.path.isabs(model_path):
        model_path = os.path.join(os.path.dirname(__file__), model_path)

    # API Key：命令行参数 > 环境变量
    groq_api_key = args.groq_api_key or os.environ.get("GROQ_API_KEY", "")
    gemini_api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
    baidu_api_key = args.baidu_api_key or os.environ.get("BAIDU_OCR_API_KEY", "")
    baidu_secret_key = args.baidu_secret_key or os.environ.get("BAIDU_OCR_SECRET_KEY", "")
    ocrspace_api_key = args.ocrspace_api_key or os.environ.get("OCRSPACE_API_KEY", "helloworld")

    # B站Cookie：命令行参数 > 环境变量
    bilibili_cookie = args.bilibili_cookie or os.environ.get("BILIBILI_COOKIE", "")

    # 分P策略：--single-page 优先
    all_pages = not args.single_page

    result = video_to_subtitles(
        video_path=args.video,
        url=args.url,
        model_path=model_path,
        output_dir=args.output,
        language=args.language,
        threads=args.threads,
        asr_provider=args.asr_provider,
        groq_api_key=groq_api_key,
        groq_model=args.groq_model,
        gemini_api_key=gemini_api_key,
        gemini_model=args.gemini_model,
        ocr_enabled=not args.no_ocr,
        ocr_engine=args.ocr_engine,
        ocr_provider=args.ocr_provider,
        ocr_interval=args.ocr_interval,
        ocr_confidence=args.ocr_confidence,
        ocr_lang=args.ocr_lang,
        ocr_model_type=args.ocr_model,
        baidu_api_key=baidu_api_key,
        baidu_secret_key=baidu_secret_key,
        ocrspace_api_key=ocrspace_api_key,
        quality=args.quality,
        keep_video=args.keep_video,
        llm_enabled=not args.no_llm,
        llm_api_key=args.llm_api_key,
        bilibili_cookie=bilibili_cookie,
        all_pages=all_pages,
        translate_enabled=args.translate,
        translate_batch_size=args.translate_batch_size,
        translate_lang=args.translate_lang,
    )
