"""
LLM 结构化总结模块
将 whisper ASR 输出的原始文本，通过 LLM 整理为结构化 Markdown

使用 LongCat API (OpenAI 兼容格式)
"""

import os
import json
from pathlib import Path
from typing import Optional


class LLMSummarizer:
    """调用 LLM 将 ASR 原始文本整理为结构化 Markdown"""

    # LongCat API 配置（从 Hermes config.yaml 读取）
    DEFAULT_BASE_URL = "https://api.longcat.chat/openai"
    DEFAULT_MODEL = "LongCat-2.0-Preview"

    # 系统提示词
    SYSTEM_PROMPT = """你是一个专业的技术视频内容整理助手，擅长将语音转写文本整理为结构化的技术文档。

你的任务：
1. **纠正语音识别错误**：识别并修正同音字、音译错误（如"查迹基毕地"→"ChatGPT"、"危机百克"→"维基百科"）
2. **去除口语化表达**：删除"然后"、"好这里"、"大家可以看到"、"嗯"、"啊"等填充词
3. **结构化组织**：按主题分段，添加清晰的层级标题（## / ###）
4. **提取核心概念**：识别技术术语、工具名称、操作步骤
5. **格式化输出**：使用 Markdown 格式（加粗、表格、列表、代码块）
6. **保持信息完整**：不遗漏重要技术细节和具体示例

输出格式参考：
- 视频标题作为一级标题
- 核心功能/亮点用加粗+列表
- 技术概念用表格对比
- 操作步骤用有序列表
- 技术术语保持英文原名"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        # 从参数或环境变量获取配置
        self.api_key = api_key or os.environ.get("LONGCAT_API_KEY", "")
        self.base_url = base_url or self.DEFAULT_BASE_URL
        self.model = model or self.DEFAULT_MODEL

        if not self.api_key:
            raise ValueError(
                "LongCat API Key 未配置。\n"
                "请设置环境变量 LONGCAT_API_KEY 或传入 api_key 参数。"
            )

        # 延迟导入，避免强制依赖
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        except ImportError:
            raise ImportError(
                "需要安装 openai 包: pip install openai"
            )

    def structure_transcription(
        self,
        raw_text: str,
        video_title: str = "",
        video_info: Optional[dict] = None,
        ocr_text: str = "",
    ) -> str:
        """
        将 ASR 原始文本整理为结构化 Markdown

        Args:
            raw_text: whisper ASR 输出的原始文本
            video_title: 视频标题
            video_info: 视频元信息（UP主、时长等）
            ocr_text: OCR 从视频帧中识别的补充文字（可选）

        Returns:
            结构化 Markdown 文本
        """
        # 构建用户提示词
        context_parts = []
        if video_title:
            context_parts.append(f"视频标题：{video_title}")
        if video_info:
            if video_info.get("uploader"):
                context_parts.append(f"UP主：{video_info['uploader']}")
            if video_info.get("duration"):
                mins = video_info["duration"] // 60
                secs = video_info["duration"] % 60
                context_parts.append(f"视频时长：{mins}分{secs}秒")
            if video_info.get("webpage_url"):
                context_parts.append(f"视频链接：{video_info['webpage_url']}")

        context_str = "\n".join(context_parts) if context_parts else "无"

        # OCR 补充文字
        ocr_section = ""
        if ocr_text:
            ocr_section = f"""
视频画面 OCR 识别文字（从视频帧中提取，时间戳格式 [MM:SS]）：
---
{ocr_text}
---
"""

        user_prompt = f"""请整理以下B站视频的语音转写文本，输出结构化的Markdown文档。

视频信息：
{context_str}

语音转写文本（包含语音识别错误，需要纠正）：
---
{raw_text}
---
{ocr_section}
输出要求：
1. 纠正所有同音字和音译错误
2. 按主题分段，添加清晰的标题层级
3. 去除口语化填充词，保留技术细节
4. 使用表格对比关键概念
5. 如果 OCR 识别到了视频画面中的文字（如 PPT、代码、标题），请将其融入对应章节
6. 输出完整的 Markdown 文档："""

        print(f"[LLMSummarizer] 调用 LLM 整理文本 ({len(raw_text)} 字)...")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=8192,
            temperature=0.3,  # 低温度保证事实准确性
        )

        result = response.choices[0].message.content
        print(f"[LLMSummarizer] 整理完成 ({len(result)} 字)")
        return result

    def save_structured_markdown(
        self,
        structured_text: str,
        output_path: str,
        raw_text: Optional[str] = None,
    ) -> str:
        """
        保存结构化 Markdown 到文件

        Args:
            structured_text: LLM 生成的结构化文本
            output_path: 输出文件路径
            raw_text: 原始 ASR 文本（可选，追加到文件末尾作为参考）

        Returns:
            保存的文件路径
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        content_parts = [structured_text]

        if raw_text:
            content_parts.append("\n\n---\n\n## 附录：原始 ASR 转写\n")
            content_parts.append(raw_text)

        full_content = "\n".join(content_parts)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(full_content)

        print(f"[LLMSummarizer] 已保存: {output_path}")
        return output_path


def load_api_key_from_hermes_config() -> Optional[str]:
    """从 Hermes config.yaml 读取 LongCat API Key"""
    import yaml

    config_paths = [
        os.path.expanduser("~/.hermes/config.yaml"),
        ".hermes/config.yaml",
    ]

    for path in config_paths:
        if os.path.exists(path):
            with open(path, "r") as f:
                config = yaml.safe_load(f)
            # 从 model.api_key 读取
            model_config = config.get("model", {})
            api_key = model_config.get("api_key", "")
            if api_key:
                return api_key

    return None
