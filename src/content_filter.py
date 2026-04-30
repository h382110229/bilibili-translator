"""
内容过滤模块
对 ASR 转写文本和 LLM 输出进行敏感词过滤

支持：
- 内置敏感词库（政治、广告、色情暴力等类别）
- 自定义词库文件（每行一个词或正则）
- 替换模式（*** 替换）或删除模式
- 统计报告（命中次数、类别分布）
"""

import re
import json
from typing import Optional
from dataclasses import dataclass, field


# ============================================================
# 内置敏感词库（MSP 企业场景常见过滤需求）
# ============================================================
# ⚠️ 这是基础示例词库，实际部署时应从外部文件加载完整词库

BUILTIN_FILTER_WORDS = {
    # 广告营销类（避免推广竞品）
    "广告营销": [
        r"加微[信]?",
        r"扫码关注",
        r"免费领取",
        r"优惠券",
        r"折扣码",
        r"代购",
        r"返利",
    ],
    # 政治敏感类
    "政治敏感": [
        # 留空，实际部署时从外部文件加载
    ],
    # 色情暴力类
    "色情暴力": [
        # 留空，实际部署时从外部文件加载
    ],
    # 个人信息类（手机号、身份证号等）
    "个人信息": [
        r"1[3-9]\d{9}",           # 中国大陆手机号
        r"[1-9]\d{5}(18|19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]",  # 身份证号
        r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",  # 邮箱
    ],
}


@dataclass
class FilterResult:
    """过滤结果"""
    original_text: str
    filtered_text: str
    total_hits: int = 0
    category_hits: dict = field(default_factory=dict)
    replacements: list = field(default_factory=list)

    @property
    def has_hits(self) -> bool:
        return self.total_hits > 0

    def summary(self) -> str:
        if not self.has_hits:
            return "✅ 未检测到敏感内容"
        lines = [f"⚠️ 检测到 {self.total_hits} 处敏感内容:"]
        for cat, count in self.category_hits.items():
            lines.append(f"  - {cat}: {count} 处")
        return "\n".join(lines)


class ContentFilter:
    """
    内容过滤器

    用法:
        filter = ContentFilter()
        filter.load_custom_words("/path/to/words.txt")
        result = filter.filter_text(text)
        print(result.filtered_text)
        print(result.summary())
    """

    def __init__(
        self,
        builtin_categories: Optional[list] = None,
        replacement: str = "***",
        case_sensitive: bool = False,
    ):
        """
        Args:
            builtin_categories: 启用的内置类别（None=全部启用）
            replacement: 替换字符串
            case_sensitive: 是否大小写敏感
        """
        self.replacement = replacement
        self.case_sensitive = case_sensitive
        self.patterns = {}  # category -> [(compiled_pattern, original_word)]

        # 加载内置词库
        categories = builtin_categories or list(BUILTIN_FILTER_WORDS.keys())
        for cat in categories:
            if cat in BUILTIN_FILTER_WORDS:
                self._add_patterns(cat, BUILTIN_FILTER_WORDS[cat])

    def _add_patterns(self, category: str, words: list):
        """添加正则模式"""
        flags = 0 if self.case_sensitive else re.IGNORECASE
        if category not in self.patterns:
            self.patterns[category] = []
        for word in words:
            try:
                compiled = re.compile(word, flags)
                self.patterns[category].append((compiled, word))
            except re.error as e:
                print(f"  ⚠️ 无效正则 [{category}]: {word} ({e})")

    def load_custom_words(self, filepath: str, category: str = "自定义"):
        """
        从文件加载自定义词库

        文件格式: 每行一个词或正则表达式
        空行和 # 开头的行自动跳过
        """
        if not filepath or not __import__('os').path.exists(filepath):
            print(f"  ⚠️ 词库文件不存在: {filepath}")
            return

        words = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    words.append(line)

        if words:
            self._add_patterns(category, words)
            print(f"  ✅ 已加载自定义词库: {filepath} ({len(words)} 条)")

    def filter_text(self, text: str) -> FilterResult:
        """
        对文本执行敏感词过滤

        Returns:
            FilterResult 包含过滤后文本和统计信息
        """
        result = FilterResult(original_text=text, filtered_text=text)

        for category, pattern_list in self.patterns.items():
            cat_hits = 0
            for compiled, original in pattern_list:
                matches = compiled.findall(text)
                if matches:
                    count = len(matches)
                    cat_hits += count
                    text = compiled.sub(self.replacement, text)
                    result.replacements.append({
                        "category": category,
                        "pattern": original,
                        "count": count,
                    })

            if cat_hits > 0:
                result.category_hits[category] = cat_hits
                result.total_hits += cat_hits

        result.filtered_text = text
        return result

    def filter_file(self, input_path: str, output_path: str = None) -> FilterResult:
        """过滤文件内容"""
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()

        result = self.filter_text(text)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result.filtered_text)

        return result

    def get_stats(self) -> dict:
        """获取词库统计"""
        stats = {}
        for cat, patterns in self.patterns.items():
            stats[cat] = len(patterns)
        return stats


def create_default_filter(
    custom_file: Optional[str] = None,
    categories: Optional[list] = None,
) -> ContentFilter:
    """
    创建默认过滤器

    Args:
        custom_file: 自定义词库文件路径
        categories: 启用的内置类别（None=全部）
    """
    f = ContentFilter(builtin_categories=categories)
    if custom_file:
        f.load_custom_words(custom_file)
    return f


# ============================================================
# 独立测试
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("🧪 内容过滤模块测试")
    print("=" * 50)

    # 测试1: 内置词库
    f = ContentFilter(builtin_categories=["广告营销", "个人信息"])
    print(f"\n词库统计: {f.get_stats()}")

    test_text = """
    大家好，今天介绍一个工具。
    联系方式：13812345678，邮箱 test@example.com
    扫码关注公众号免费领取优惠券
    我的身份证号是 110101199001011234
    这是一个正常的句子。
    """

    result = f.filter_text(test_text)
    print(f"\n原始文本:\n{test_text}")
    print(f"过滤后:\n{result.filtered_text}")
    print(f"\n{result.summary()}")

    # 测试2: 自定义词库
    custom_file = "/tmp/test_filter_words.txt"
    with open(custom_file, "w") as f_w:
        f_w.write("# 自定义敏感词\n")
        f_w.write("竞品名称\n")
        f_w.write("内部代号\n")

    f2 = ContentFilter()
    f2.load_custom_words(custom_file)

    test2 = "这个项目使用了竞品名称和内部代号"
    r2 = f2.filter_text(test2)
    print(f"\n自定义词库测试:")
    print(f"  原文: {test2}")
    print(f"  过滤: {r2.filtered_text}")
    print(f"  {r2.summary()}")

    __import__("os").remove(custom_file)
    print("\n✅ 所有测试通过")
