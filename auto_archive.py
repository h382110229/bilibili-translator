#!/usr/bin/env python3
"""
B站视频AI转译 → 一键归档到 Obsidian 知识库
================================================

用法:
    python3 auto_archive.py --url <B站视频URL> [--no-ocr] [--keep-video]

流程:
    1. 下载视频 (B站API / yt-dlp)
    2. 提取音频 (FFmpeg)
    3. ASR 语音转写 (whisper-cli)
    3.5. OCR 视频帧文字识别 (PaddleOCR，可选，--no-ocr 跳过)
    4. LLM 结构化整理 (LongCat，融合 ASR + OCR)
    4.5. 内容过滤 (敏感词替换，可选，--no-filter 跳过)
    5. 生成带 frontmatter + wikilinks 的 Markdown
    6. 复制到 Obsidian 知识库
    7. Git 自动提交

输出文件名规则:
    - 使用 B站视频标题作为文件名（去除非法字符）
    - 示例: "Hermes Agent高级玩法！微信扫码即用+LLM Wiki知识库+Obsidian图谱.md"
"""

import argparse
import os
import sys
import shutil
import json
from pathlib import Path
from datetime import datetime

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from bilibili_downloader import UniversalDownloader, BilibiliDownloader, VideoInfo
from audio_processor import AudioProcessor
from transcribe import WhisperTranslator
from llm_summarizer import LLMSummarizer, load_api_key_from_hermes_config
from video_frame_extractor import VideoFrameExtractor
from ocr_processor import OCRProcessor
from content_filter import ContentFilter, create_default_filter

# Obsidian 知识库路径（可通过环境变量覆盖）
OBSIDIAN_VAULT = os.environ.get("OBSIDIAN_VAULT", os.path.expanduser("~/Github/HawkNote"))
OBSIDIAN_BILIBILI_DIR = os.environ.get(
    "OBSIDIAN_BILIBILI_DIR",
    os.path.join(OBSIDIAN_VAULT, "学习资源", "B站视频笔记自动化")
)


def sanitize_filename(title: str, max_len: int = 80) -> str:
    """
    将视频标题转换为安全的文件名（保留中文，去除文件系统非法字符）
    
    规则:
        - 保留中文、英文、数字、空格
        - 去除 / \ : * ? " < > | 等非法字符
        - 空格保留（不替换为下划线，保持可读性）
        - 限制最大长度
    """
    # 去除文件系统非法字符
    illegal_chars = r'\/:*?"<>|'
    for ch in illegal_chars:
        title = title.replace(ch, '')
    # 去除首尾空白
    title = title.strip()
    # 限制长度
    if len(title) > max_len:
        title = title[:max_len]
    return title


# === Wikilink 自动化 ===

def build_vault_index(vault_path: str) -> list:
    """扫描知识库所有 .md 文件，建立标题索引。"""
    index = []
    exclude_dirs = {".git", ".obsidian", "node_modules", "__pycache__"}
    for root, dirs, files in os.walk(vault_path):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for fn in files:
            if not fn.endswith(".md"):
                continue
            title = fn[:-3]
            rel_path = os.path.relpath(os.path.join(root, fn), vault_path)
            index.append({"title": title, "path": rel_path, "filename": fn})
    return index


def auto_wikilinks(text: str, vault_index: list, already_linked: set = None) -> tuple:
    """
    在文本中自动插入 [[wikilink]]。
    策略: 按标题长度降序匹配，每标题只 link 第一次出现，
          跳过 frontmatter 和代码块区域。
    返回: (插入 wikilink 后的文本, 匹配到的 wikilink 列表)
    """
    if already_linked is None:
        already_linked = set()
    matched_links = []
    sorted_index = sorted(vault_index, key=lambda x: len(x["title"]), reverse=True)
    lines = text.split("\n")
    in_frontmatter = False
    in_code_block = False
    result_lines = []
    for line in lines:
        if line.strip() == "---":
            in_frontmatter = not in_frontmatter
            result_lines.append(line)
            continue
        if in_frontmatter or in_code_block:
            result_lines.append(line)
            if line.strip().startswith("```"):
                in_code_block = not in_code_block
            continue
        if line.strip().startswith("```"):
            in_code_block = True
            result_lines.append(line)
            continue
        new_line = line
        for entry in sorted_index:
            title = entry["title"]
            if len(title) < 2 or title in already_linked:
                continue
            if f"[[{title}]]" in new_line:
                already_linked.add(title)
                matched_links.append(title)
                continue
            if title in new_line:
                new_line = new_line.replace(title, f"[[{title}]]", 1)
                already_linked.add(title)
                matched_links.append(title)
        result_lines.append(new_line)
    return "\n".join(result_lines), matched_links


def generate_wikilink_footer(matched_links: list, default_links: list = None) -> str:
    """生成相关链接 footer，去重排序"""
    all_links = list(matched_links)
    if default_links:
        all_links.extend(default_links)
    seen, unique = set(), []
    for l in all_links:
        k = l.strip()
        if k not in seen:
            seen.add(k)
            unique.append(k)
    if not unique:
        return ""
    lines = ["\n---\n\n## 相关链接\n"]
    for link in sorted(unique):
        lines.append(f"- [[{link}]]")
    return "\n".join(lines)


def generate_frontmatter(video_info, video_url: str, has_llm: bool = True) -> str:
    """生成 Obsidian frontmatter"""
    now = datetime.now().strftime("%Y-%m-%d")
    duration_min = video_info.duration // 60
    duration_sec = video_info.duration % 60
    
    lines = [
        "---",
        f"title: {video_info.title}",
        "type: bilibili-transcript",
        f"tags: [B站视频, AI, 自动转译]",
        f"source: bilibili",
    ]
    if video_info.bv_id:
        lines.append(f"video_id: {video_info.bv_id}")
    lines.extend([
        f"url: {video_url}",
        f"upName: {video_info.uploader}",
        f"duration: {duration_min}分{duration_sec}秒",
        f"transcribe_date: {now}",
        f"transcribe_engine: whisper-cli",
    ])
    if has_llm:
        lines.append(f"llm_engine: LongCat-2.0-Preview")
        lines.append(f"llm_task: ASR文本结构化整理")
    lines.append("---")
    return "\n".join(lines)


def generate_obsidian_markdown(
    video_info,
    video_url: str,
    structured_text: str,
    raw_text: str = "",
    vault_path: str = None,
) -> str:
    """生成完整的 Obsidian Markdown 文件（含自动 wikilink）"""
    now = datetime.now().strftime("%Y-%m-%d")
    duration_min = video_info.duration // 60
    duration_sec = video_info.duration % 60

    # Frontmatter
    frontmatter = generate_frontmatter(video_info, video_url)

    # 文件头
    header = f"""# {video_info.title}

> **UP主：{video_info.uploader}** | **时长：{duration_min}分{duration_sec}秒** | [视频链接]({video_url})
>
> 📝 本笔记由 whisper-cli ASR 转写 → LongCat LLM 结构化整理自动生成
> 📅 转译日期：{now}

---

"""

    # LLM 结构化内容
    body = structured_text

    # 附录：原始 ASR 文本
    appendix = ""
    if raw_text:
        appendix = f"""

---

## 附录：原始 ASR 转写

{raw_text}
"""

    # === 自动 wikilink ===
    # 先组合 frontmatter + header + body 做 wikilink 分析
    # （跳过 frontmatter 区域，在 auto_wikilinks 内部处理）
    pre_wikilink = frontmatter + "\n" + header + body
    default_links = ["B站视频AI转译MVP项目", "Hermes-Agent", "LLM-Wiki方法论"]

    if vault_path and os.path.isdir(vault_path):
        try:
            vault_index = build_vault_index(vault_path)
            linked_text, matched = auto_wikilinks(
                pre_wikilink, vault_index,
                already_linked=set(default_links),
            )
            if matched:
                print(f"  🔗 自动 wikilink: {', '.join(matched[:8])}{'...' if len(matched) > 8 else ''}")
            footer = generate_wikilink_footer(matched, default_links)
        except Exception as e:
            print(f"  ⚠️ wikilink 分析失败: {e}，使用默认链接")
            footer = generate_wikilink_footer([], default_links)
    else:
        footer = generate_wikilink_footer([], default_links)

    return linked_text + appendix + footer


def archive_to_obsidian(md_content: str, filename: str, video_info) -> str:
    """
    将 Markdown 文件保存到 Obsidian 知识库
    
    Args:
        md_content: 完整的 Markdown 内容
        filename: 文件名（不含路径，含 .md 扩展名）
        video_info: 视频信息
    
    Returns:
        保存的完整路径
    """
    # 确保目标目录存在
    os.makedirs(OBSIDIAN_BILIBILI_DIR, exist_ok=True)
    
    output_path = os.path.join(OBSIDIAN_BILIBILI_DIR, filename)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    
    print(f"\n  📄 已保存到 Obsidian: {output_path}")
    return output_path


def git_commit(filepath: str, video_title: str):
    """Git 自动提交"""
    import subprocess
    
    try:
        # 只 commit 新增的这一个文件
        subprocess.run(
            ["git", "add", filepath],
            cwd=OBSIDIAN_VAULT,
            capture_output=True,
            timeout=10,
        )
        subprocess.run(
            ["git", "commit", "-m", f"B站视频自动转译: {video_title[:50]}"],
            cwd=OBSIDIAN_VAULT,
            capture_output=True,
            timeout=10,
        )
        print(f"  ✅ Git 已提交")
    except Exception as e:
        print(f"  ⚠️ Git 提交失败: {e}（不影响文件保存）")


def auto_archive(
    url: str,
    output_dir: str = "output",
    model_path: str = None,
    language: str = "zh",
    threads: int = 4,
    no_ocr: bool = False,
    keep_video: bool = False,
    no_llm: bool = False,
    llm_api_key: str = None,
    force_reprocess: bool = False,
    no_filter: bool = False,
    filter_file: str = None,
):
    """
    一键转译 + 归档主流程

    缓存机制:
        - 每个步骤完成后，中间结果保存到 .cache/<safe_name>/ 目录
        - 下次运行时，如果缓存存在且未指定 --force-reprocess，则跳过已完成步骤
        - 缓存文件:
            video_info.json  → 视频信息 + 下载路径
            asr_result.json  → ASR 转写结果
            ocr_text.txt     → OCR 识别文字
            llm_result.txt   → LLM 结构化结果
            manifest.json    → 处理状态清单
    """
    print("=" * 60)
    print("🎬 B站视频AI转译 → Obsidian 知识库")
    print(f"URL: {url}")
    print("=" * 60)

    # === 缓存目录 ===
    cache_dir = os.path.join(output_dir, ".cache")
    os.makedirs(cache_dir, exist_ok=True)

    # === 缓存帮助函数 ===
    def _cache_path(name: str) -> str:
        return os.path.join(cache_dir, name)

    def _save_json(name: str, data):
        with open(_cache_path(name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_json(name: str):
        p = _cache_path(name)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _save_text(name: str, text: str):
        with open(_cache_path(name), "w", encoding="utf-8") as f:
            f.write(text)

    def _load_text(name: str) -> str | None:
        p = _cache_path(name)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return f.read()
        return None

    def _step_done(step: str) -> bool:
        m = _load_json("manifest.json") or {}
        return step in m.get("completed_steps", [])

    def _mark_done(step: str, **meta):
        m = _load_json("manifest.json") or {"completed_steps": [], "meta": {}}
        if step not in m["completed_steps"]:
            m["completed_steps"].append(step)
        m["meta"].update(meta)
        _save_json("manifest.json", m)

    # === 断点续传：从缓存恢复 ===
    cached_video_info = _load_json("video_info.json")
    cached_asr = _load_json("asr_result.json")
    cached_ocr = _load_text("ocr_text.txt")
    cached_llm = _load_text("llm_result.txt")

    if not force_reprocess and cached_video_info:
        steps_done = _load_json("manifest.json") or {}
        done_list = steps_done.get("completed_steps", [])
        if done_list:
            print(f"\n📋 发现缓存，已完成步骤: {done_list}")
            print(f"   使用 --force-reprocess 强制重新处理")
    
    # Step 1: 获取视频信息
    print("\n[1/5] 获取视频信息...")
    downloader = UniversalDownloader(quality=32)

    if not force_reprocess and _step_done("download") and cached_video_info:
        # 从缓存恢复（download 步骤已标记 video_info 也完成）
        vi = cached_video_info
        video_info = VideoInfo(
            title=vi["title"],
            uploader=vi.get("uploader", ""),
            duration=vi.get("duration", 0),
            bv_id=vi.get("bv_id", ""),
        )
        video_path = vi.get("video_path", "")
        print(f"  📂 从缓存恢复视频信息: {video_info.title}")
        print(f"  📂 从缓存恢复已下载视频: {video_path}")
    else:
        try:
            video_info = downloader.get_info(url)
        except Exception as e:
            print(f"  ❌ 获取视频信息失败: {e}")
            return None

        print(f"  标题: {video_info.title}")
        print(f"  UP主: {video_info.uploader}")
        print(f"  时长: {video_info.duration // 60}分{video_info.duration % 60}秒")
        if video_info.bv_id:
            print(f"  BV号: {video_info.bv_id}")

    # 生成安全文件名（直接用视频标题）
    safe_name = sanitize_filename(video_info.title)
    obs_filename = f"{safe_name}.md"
    print(f"  📝 输出文件名: {obs_filename}")

    # Step 2: 下载视频
    print("\n[2/5] 下载视频...")

    if not force_reprocess and _step_done("download") and cached_video_info and os.path.exists(video_path):
        print(f"  📂 从缓存恢复已下载视频: {video_path}")
    else:
        video_dir = os.path.join(output_dir, "videos")
        try:
            video_path, video_info = downloader.download(url, video_dir)
            print(f"  ✅ 视频已下载: {video_path}")
        except Exception as e:
            print(f"  ❌ 下载失败: {e}")
            return None

    # 缓存视频信息
    _save_json("video_info.json", {
        "title": video_info.title,
        "uploader": video_info.uploader,
        "duration": video_info.duration,
        "bv_id": video_info.bv_id,
        "video_path": video_path,
        "url": url,
    })
    _mark_done("download")

    # Step 3: 提取音频 + ASR
    print("\n[3/5] 语音转写 (ASR)...")
    processor = AudioProcessor()

    if model_path is None:
        default_model = os.path.join(os.path.dirname(__file__), "models", "ggml-base.bin")
        model_path = default_model if os.path.exists(default_model) else "ggml-base.bin"

    translator = WhisperTranslator(
        model_path=model_path,
        language=language,
        threads=threads,
    )

    os.makedirs(output_dir, exist_ok=True)
    audio_path = os.path.join(output_dir, f"{safe_name}.wav")

    if not force_reprocess and _step_done("asr") and cached_asr:
        asr_result = cached_asr
        raw_text = asr_result["text"]
        print(f"  📂 从缓存恢复 ASR 结果: {len(raw_text)} 字, {len(asr_result['segments'])} 个片段")
    else:
        try:
            processor.extract_audio(video_path, audio_path)
            asr_result = translator.transcribe(audio_path)
            raw_text = asr_result["text"]
            print(f"  ✅ ASR 完成: {len(raw_text)} 字, {len(asr_result['segments'])} 个片段")
        except Exception as e:
            print(f"  ❌ ASR 失败: {e}")
            return None

    # 缓存 ASR 结果
    _save_json("asr_result.json", asr_result)
    _mark_done("asr", raw_text_len=len(raw_text))

    # Step 3.5: OCR 视频帧文字识别
    ocr_text = ""
    if not no_ocr:
        print("\n[3.5/5] OCR 视频帧文字识别...")

        if not force_reprocess and _step_done("ocr") and cached_ocr is not None:
            ocr_text = cached_ocr
            ocr_lines = len(ocr_text.splitlines()) if ocr_text else 0
            print(f"  📂 从缓存恢复 OCR 结果: {ocr_lines} 条补充")
        else:
            try:
                frame_extractor = VideoFrameExtractor()
                ocr_processor = OCRProcessor(lang="ch")

                # 提取帧（去重模式：自动跳过相似帧，上限60帧）
                frames_dir = os.path.join(output_dir, "frames", safe_name)
                print(f"  提取视频帧(去重)到: {frames_dir}")
                deduped = frame_extractor.extract_frames_dedup(
                    video_path=video_path,
                    output_dir=frames_dir,
                    interval=10,
                    quality=3,
                    max_frames=60,
                )
                frame_paths = [fp for fp, _ in deduped]
                frame_timestamps = {fp: ts for fp, ts in deduped}
                print(f"  去重后 {len(frame_paths)} 帧待识别")

                if frame_paths:
                    # OCR 识别（传入实际时间戳）
                    ocr_results = []
                    total = len(frame_paths)
                    for i, fp in enumerate(frame_paths):
                        ts = frame_timestamps[fp]
                        result = ocr_processor.recognize_frame(
                            image_path=fp,
                            timestamp=ts,
                            confidence_threshold=0.5,
                        )
                        if result.texts:
                            ocr_results.append(result)
                        if (i + 1) % 10 == 0 or i == total - 1:
                            print(f"  OCR 进度: {i+1}/{total} (识别到 {len(ocr_results)} 帧有文字)")

                    if ocr_results:
                        # 合并 OCR 与 ASR
                        merged = ocr_processor.merge_ocr_with_asr(
                            ocr_results=ocr_results,
                            asr_segments=asr_result["segments"],
                            time_tolerance=3.0,
                        )
                        # 提取 OCR 补充的文字
                        ocr_supplements = []
                        for m in merged:
                            if m.get("source") in ("ocr_only", "asr+ocr") and m.get("ocr_text"):
                                ts = m["start"]
                                mins = int(ts // 60)
                                secs = int(ts % 60)
                                ocr_supplements.append(f"[{mins:02d}:{secs:02d}] {m['ocr_text']}")

                        if ocr_supplements:
                            ocr_text = "\n".join(ocr_supplements)
                            print(f"  ✅ OCR 识别完成: {len(ocr_results)} 帧有文字, {len(ocr_supplements)} 条补充")
                        else:
                            print(f"  ✅ OCR 识别完成: 无新增文字")
                    else:
                        print(f"  ✅ OCR 识别完成: 未识别到文字")
                else:
                    print(f"  ⚠️ 未提取到视频帧")

                # 清理帧文件
                if os.path.exists(frames_dir):
                    shutil.rmtree(frames_dir)
                    print(f"  🗑️ 帧文件已清理")

            except ImportError as e:
                print(f"  ⚠️ OCR 依赖未安装: {e}")
                print(f"  跳过 OCR 步骤（不影响后续流程）")
            except Exception as e:
                print(f"  ⚠️ OCR 识别失败: {e}")
                print(f"  跳过 OCR 步骤（不影响后续流程）")

        # 缓存 OCR 结果
        _save_text("ocr_text.txt", ocr_text)
        _mark_done("ocr", ocr_lines=len(ocr_text.splitlines()) if ocr_text else 0)
    else:
        print("\n[3.5/5] 跳过 OCR")

    # Step 4: LLM 结构化
    structured_text = None
    if not no_llm:
        print("\n[4/5] LLM 结构化整理...")
        api_key = llm_api_key or load_api_key_from_hermes_config()
        if api_key:
            if not force_reprocess and _step_done("llm") and cached_llm:
                structured_text = cached_llm
                print(f"  📂 从缓存恢复 LLM 结果: {len(structured_text)} 字")
            else:
                try:
                    summarizer = LLMSummarizer(api_key=api_key)
                    video_meta = {
                        "title": video_info.title,
                        "uploader": video_info.uploader,
                        "duration": video_info.duration,
                        "webpage_url": url,
                    }
                    structured_text = summarizer.structure_transcription(
                        raw_text=raw_text,
                        video_title=video_info.title,
                        video_info=video_meta,
                        ocr_text=ocr_text,
                    )
                    print(f"  ✅ LLM 结构化完成: {len(structured_text)} 字")
                    # 缓存 LLM 结果
                    _save_text("llm_result.txt", structured_text)
                    _mark_done("llm", llm_len=len(structured_text))
                except Exception as e:
                    print(f"  ⚠️ LLM 结构化失败: {e}")
                    print("  将使用原始 ASR 文本归档")
        else:
            print("  ⚠️ 未找到 API Key，跳过 LLM 结构化")
    else:
        print("\n[4/5] 跳过 LLM 结构化")

    # Step 4.5: 内容过滤（敏感词替换）
    if no_filter:
        print("\n[4.5/5] 跳过内容过滤")
    else:
        print("\n[4.5/5] 内容过滤...")
        try:
            content_filter = create_default_filter(custom_file=filter_file)
            filter_result = content_filter.filter_text(structured_text or raw_text)
            if filter_result.has_hits:
                print(f"  ⚠️ 命中 {filter_result.total_hits} 处敏感词:")
                for cat, count in filter_result.category_hits.items():
                    print(f"    - {cat}: {count} 处")
                # 用过滤后的文本替换
                if structured_text:
                    structured_text = filter_result.filtered_text
                else:
                    raw_text = filter_result.filtered_text
                print(f"  ✅ 已替换为 {content_filter.replacement}")
            else:
                print(f"  ✅ 未检测到敏感内容")
        except Exception as e:
            print(f"  ⚠️ 内容过滤失败: {e}（跳过，使用原始文本）")

    # Step 5: 生成 Obsidian Markdown + 归档
    print("\n[5/5] 归档到 Obsidian 知识库...")

    if not force_reprocess and _step_done("archive"):
        print(f"  📂 归档已完成（缓存），跳过")
        # 从 manifest 恢复 obs_path
        _m = _load_json("manifest.json") or {}
        obs_path = _m.get("meta", {}).get("obs_path", "")
    else:
        if structured_text:
            md_content = generate_obsidian_markdown(
                video_info, url, structured_text, raw_text,
                vault_path=OBSIDIAN_VAULT,
            )
        else:
            # 没有 LLM 时，用原始文本
            md_content = generate_frontmatter(video_info, url, has_llm=False) + "\n\n"
            md_content += f"# {video_info.title}\n\n"
            md_content += f"> **UP主：{video_info.uploader}** | **时长：{video_info.duration // 60}分{video_info.duration % 60}秒** | [视频链接]({url})\n\n"
            md_content += "---\n\n"
            md_content += "## ASR 转写文本\n\n"
            md_content += raw_text

        obs_path = archive_to_obsidian(md_content, obs_filename, video_info)

        # Git 提交
        git_commit(obs_path, video_info.title)
        _mark_done("archive", obs_path=obs_path)
    
    # 清理临时文件
    if not keep_video:
        for f in [video_path, audio_path]:
            if f and os.path.exists(f):
                os.remove(f)
        print(f"  🗑️ 临时文件已清理")
    
    # 输出摘要
    print("\n" + "=" * 60)
    print("✅ 转译 + 归档完成!")
    print(f"  视频: {video_info.title}")
    print(f"  UP主: {video_info.uploader}")
    print(f"  Obsidian 路径: {obs_path}")
    print(f"  文件名: {obs_filename}")
    if structured_text:
        print(f"  ASR 原始: {len(raw_text)} 字")
        print(f"  LLM 结构化: {len(structured_text)} 字")
        print(f"  压缩比: {len(structured_text)/len(raw_text)*100:.0f}%")
    print("=" * 60)
    
    return {
        "obsidian_path": obs_path,
        "filename": obs_filename,
        "video_info": video_info,
        "asr_text": raw_text,
        "structured_text": structured_text,
    }


def batch_archive(
    url_file: str,
    output_dir: str = "output",
    model_path: str = None,
    language: str = "zh",
    threads: int = 4,
    no_ocr: bool = False,
    keep_video: bool = False,
    no_llm: bool = False,
    llm_api_key: str = None,
    force_reprocess: bool = False,
    delay: int = 5,
    no_filter: bool = False,
    filter_file: str = None,
):
    """
    批量转译 + 归档

    url_file: 文本文件，每行一个 URL（空行和 # 开头行自动跳过）
    delay: 每个视频处理间隔（秒），避免 API 限流
    """
    # 读取 URL 列表
    with open(url_file, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    urls = []
    for line in raw_lines:
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)

    total = len(urls)
    print("=" * 60)
    print(f"📋 批量处理模式")
    print(f"   文件: {url_file}")
    print(f"   共 {total} 个视频")
    print("=" * 60)

    if total == 0:
        print("❌ 未找到有效 URL")
        return []

    # 结果收集
    results = []
    success = 0
    failed = 0
    skipped = 0

    for i, url in enumerate(urls, 1):
        print(f"\n{'─' * 60}")
        print(f"[{i}/{total}] {url}")
        print(f"{'─' * 60}")

        try:
            result = auto_archive(
                url=url,
                output_dir=output_dir,
                model_path=model_path,
                language=language,
                threads=threads,
                no_ocr=no_ocr,
                keep_video=keep_video,
                no_llm=no_llm,
                llm_api_key=llm_api_key,
                force_reprocess=force_reprocess,
                no_filter=no_filter,
                filter_file=filter_file,
            )
            if result:
                results.append({"url": url, "status": "ok", "path": result.get("obsidian_path", "")})
                success += 1
            else:
                results.append({"url": url, "status": "skipped", "path": ""})
                skipped += 1
        except Exception as e:
            print(f"  ❌ 处理失败: {e}")
            results.append({"url": url, "status": "error", "error": str(e)})
            failed += 1

        # 间隔延迟（最后一个不需要）
        if i < total and delay > 0:
            print(f"  ⏳ 等待 {delay}s 后继续...")
            import time
            time.sleep(delay)

    # 批量报告
    print("\n" + "=" * 60)
    print(f"📊 批量处理完成")
    print(f"   总计: {total} | ✅ 成功: {success} | ⚠️ 跳过: {skipped} | ❌ 失败: {failed}")
    print("=" * 60)

    if results:
        print("\n📋 处理明细:")
        for r in results:
            status_icon = {"ok": "✅", "skipped": "⚠️", "error": "❌"}.get(r["status"], "?")
            title = r["path"].split("/")[-1] if r.get("path") else r.get("error", "未知")
            print(f"   {status_icon} {r['url'][:60]}")
            print(f"      → {title}")

    # 保存报告
    report_path = os.path.join(output_dir, f"batch_report_{__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "total": total,
            "success": success,
            "failed": failed,
            "skipped": skipped,
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已保存: {report_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="B站视频AI转译 → 一键归档到 Obsidian 知识库",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 转译单个B站视频并归档
    python3 auto_archive.py --url https://www.bilibili.com/video/BV1zGD9BrEwe

    # 批量处理（URL列表文件）
    python3 auto_archive.py --batch-file urls.txt

    # 批量处理，跳过OCR，间隔10秒
    python3 auto_archive.py --batch-file urls.txt --no-ocr --delay 10

    # 跳过 LLM 结构化（仅 ASR）
    python3 auto_archive.py --url https://www.bilibili.com/video/BV1zGD9BrEwe --no-llm

    # 保留临时文件
    python3 auto_archive.py --url https://www.bilibili.com/video/BV1zGD9BrEwe --keep-video

URL列表文件格式 (urls.txt):
    # 注释行以 # 开头
    https://www.bilibili.com/video/BV1zGD9BrEwe
    https://www.bilibili.com/video/BV1xGD9BrEwe
    https://www.bilibili.com/video/BV1yGD9BrEwe
        """,
    )
    parser.add_argument("--url", default=None, help="单个视频URL（B站/YouTube等）")
    parser.add_argument("--batch-file", default=None, help="批量处理：URL列表文件（每行一个URL，#开头为注释）")
    parser.add_argument("--delay", type=int, default=5, help="批量模式：每个视频间隔秒数（默认: 5）")
    parser.add_argument("--output", default="output", help="临时输出目录 (默认: output)")
    parser.add_argument("--model", default=None, help="whisper 模型路径 (默认: models/ggml-base.bin)")
    parser.add_argument("--language", default="zh", help="ASR 语言 (默认: zh)")
    parser.add_argument("--threads", type=int, default=4, help="CPU 线程数 (默认: 4)")
    parser.add_argument("--no-ocr", action="store_true", help="禁用 OCR")
    parser.add_argument("--keep-video", action="store_true", help="保留下载的视频/音频文件")
    parser.add_argument("--no-llm", action="store_true", help="禁用 LLM 结构化")
    parser.add_argument("--llm-api-key", default=None, help="LongCat API Key")
    parser.add_argument("--force-reprocess", action="store_true", help="强制重新处理，忽略缓存")
    parser.add_argument("--no-filter", action="store_true", help="禁用敏感词过滤")
    parser.add_argument("--filter-file", default=None, help="自定义敏感词库文件（每行一个词或正则）")

    args = parser.parse_args()

    if not args.url and not args.batch_file:
        parser.error("必须指定 --url 或 --batch-file 之一")

    model_path = None
    if args.model:
        if args.model == "auto":
            # 自动选择最佳可用模型: medium > base
            candidates = [
                os.path.join(os.path.dirname(__file__), "models", "ggml-medium.bin"),
                os.path.join(os.path.dirname(__file__), "models", "ggml-base.bin"),
            ]
            for c in candidates:
                if os.path.isfile(c):
                    model_path = c
                    print(f"🔍 自动选择模型: {os.path.basename(c)}")
                    break
            if not model_path:
                print("⚠️ 未找到本地模型，将尝试 whisper-cli 默认模型")
        else:
            model_path = os.path.expanduser(args.model)
            if not os.path.isabs(model_path):
                model_path = os.path.join(os.path.dirname(__file__), model_path)

    # 批量模式
    if args.batch_file:
        results = batch_archive(
            url_file=args.batch_file,
            output_dir=args.output,
            model_path=model_path,
            language=args.language,
            threads=args.threads,
            no_ocr=args.no_ocr,
            keep_video=args.keep_video,
            no_llm=args.no_llm,
            llm_api_key=args.llm_api_key,
            force_reprocess=args.force_reprocess,
            no_filter=args.no_filter,
            filter_file=args.filter_file,
            delay=args.delay,
        )
        errors = [r for r in results if r.get("status") == "error"]
        if errors:
            sys.exit(1)
        sys.exit(0)

    # 单 URL 模式
    result = auto_archive(
        url=args.url,
        output_dir=args.output,
        model_path=model_path,
        threads=args.threads,
        no_ocr=args.no_ocr,
        keep_video=args.keep_video,
        no_llm=args.no_llm,
        llm_api_key=args.llm_api_key,
        force_reprocess=args.force_reprocess,
        no_filter=args.no_filter,
        filter_file=args.filter_file,
    )

    if result is None:
        sys.exit(1)
