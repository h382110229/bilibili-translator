"""
本地 LLM 翻译模块
使用 llama.cpp server (OpenAI 兼容 API) 进行中英文翻译

特点:
- 按需启动：默认不运行，调用时自动检查服务状态
- 批量翻译：支持批量处理 ASR 片段，减少 API 调用次数
- 错误恢复：自动重试 + 降级处理
- 支持 Gemma 4 reasoning tokens（自动提取 content 字段）
"""

import os
import json
import time
import subprocess
from typing import Optional


class LocalTranslator:
    """本地 LLM 翻译器（基于 llama.cpp server）"""

    DEFAULT_BASE_URL = "http://127.0.0.1:8080"
    DEFAULT_MODEL = "gemma-4-E4B"

    SYSTEM_PROMPT = """你是字幕翻译助手。将中文翻译成英文。
规则：
1. 只输出翻译结果，不要解释
2. 保持技术术语准确（如 ChatGPT、API、Python 等保持原样）
3. 保持口语化风格
4. 保持序号对应"""

    def __init__(
        self,
        base_url: str = None,
        model: str = None,
        auto_start: bool = True,
    ):
        self.base_url = base_url or self.DEFAULT_BASE_URL
        self.model = model or self.DEFAULT_MODEL

        # 检查服务状态，必要时自动启动
        if auto_start and not self._check_server():
            print("  ⚠️  Gemma 翻译服务未运行，尝试自动启动...")
            self._start_server()

    def _check_server(self) -> bool:
        """检查 llama-server 是否在运行"""
        import urllib.request
        try:
            req = urllib.request.Request(
                f"{self.base_url}/health",
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _start_server(self) -> bool:
        """启动 llama-server"""
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "start_gemma_server.sh",
        )
        if not os.path.exists(script_path):
            print(f"  ❌ 启动脚本不存在: {script_path}")
            return False

        try:
            result = subprocess.run(
                ["bash", script_path, "start"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            print(result.stdout)
            if result.returncode != 0:
                print(f"  ❌ 启动失败: {result.stderr}")
                return False

            # 等待服务就绪
            for _ in range(10):
                time.sleep(2)
                if self._check_server():
                    print("  ✅ Gemma 翻译服务已就绪")
                    return True

            print("  ❌ 服务启动超时")
            return False
        except Exception as e:
            print(f"  ❌ 启动异常: {e}")
            return False

    def _extract_content(self, response: dict) -> str:
        """从响应中提取 content，处理 reasoning_content 字段"""
        message = response.get("choices", [{}])[0].get("message", {})
        content = message.get("content", "").strip()

        # 如果 content 为空，尝试从 reasoning_content 提取
        if not content:
            reasoning = message.get("reasoning_content", "")
            if reasoning:
                # 尝试从 reasoning 中提取翻译结果
                lines = reasoning.split("\n")
                # 找到最后一个非空行作为翻译结果
                for line in reversed(lines):
                    line = line.strip()
                    if line and not line.startswith("*") and not line.startswith("1."):
                        return line

        return content

    def translate_text(
        self,
        text: str,
        source_lang: str = "zh",
        target_lang: str = "en",
        max_retries: int = 2,
    ) -> str:
        """
        翻译单段文本

        Args:
            text: 待翻译文本
            source_lang: 源语言
            target_lang: 目标语言
            max_retries: 最大重试次数

        Returns:
            翻译结果
        """
        if not text.strip():
            return ""

        prompt = f"将以下{source_lang}文本翻译成{target_lang}：\n{text}"

        for attempt in range(max_retries + 1):
            try:
                import urllib.request
                data = json.dumps({
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 1024,  # 增大以容纳 reasoning tokens
                }).encode("utf-8")

                req = urllib.request.Request(
                    f"{self.base_url}/v1/chat/completions",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    return self._extract_content(result)
            except Exception as e:
                if attempt < max_retries:
                    print(f"  ⚠️ 翻译重试 ({attempt+1}/{max_retries}): {e}")
                    time.sleep(2)
                else:
                    print(f"  ❌ 翻译失败: {e}")
                    return f"[翻译失败] {text}"

    def translate_segments(
        self,
        segments: list[dict],
        batch_size: int = 10,
        source_lang: str = "zh",
        target_lang: str = "en",
    ) -> list[dict]:
        """
        批量翻译 ASR 片段

        Args:
            segments: ASR 片段列表 [{"start": 0.0, "end": 1.0, "text": "..."}]
            batch_size: 每批处理的片段数
            source_lang: 源语言
            target_lang: 目标语言

        Returns:
            带翻译的片段列表（新增 "translated_text" 字段）
        """
        if not self._check_server():
            print("  ❌ Gemma 翻译服务不可用，跳过翻译")
            return segments

        total = len(segments)
        print(f"  📝 开始翻译 {total} 个片段 (批量大小: {batch_size})")

        translated_segments = []
        for i in range(0, total, batch_size):
            batch = segments[i:i + batch_size]
            batch_texts = [seg.get("text", "") for seg in batch]

            # 组合批量翻译请求
            combined_text = "\n".join(
                f"{j+1}. {text}" for j, text in enumerate(batch_texts)
            )
            prompt = (
                f"将以下{source_lang}文本翻译成{target_lang}，"
                f"保持序号对应，每行一个翻译结果：\n{combined_text}"
            )

            try:
                result = self.translate_text(prompt, source_lang, target_lang)
                # 解析翻译结果
                translated_lines = [
                    line.strip()
                    for line in result.split("\n")
                    if line.strip() and not line.strip().startswith("```")
                ]

                # 去除序号前缀
                import re
                cleaned_lines = []
                for line in translated_lines:
                    # 移除 "1. " 这样的序号
                    cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
                    if cleaned:
                        cleaned_lines.append(cleaned)

                # 映射回片段
                for j, seg in enumerate(batch):
                    new_seg = dict(seg)
                    if j < len(cleaned_lines):
                        new_seg["translated_text"] = cleaned_lines[j]
                    else:
                        new_seg["translated_text"] = seg.get("text", "")
                    translated_segments.append(new_seg)

            except Exception as e:
                print(f"  ⚠️ 批次 {i//batch_size + 1} 翻译失败: {e}")
                # 降级：保留原文
                for seg in batch:
                    new_seg = dict(seg)
                    new_seg["translated_text"] = seg.get("text", "")
                    translated_segments.append(new_seg)

            # 进度显示
            progress = min(i + batch_size, total)
            print(f"  📊 进度: {progress}/{total} ({progress*100//total}%)")

        return translated_segments

    @staticmethod
    def stop_server():
        """停止 Gemma 翻译服务"""
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "start_gemma_server.sh",
        )
        if os.path.exists(script_path):
            subprocess.run(
                ["bash", script_path, "stop"],
                capture_output=True,
                text=True,
            )
            print("  🛑 Gemma 翻译服务已停止")
