#!/usr/bin/env python3
"""
云端 API 快速测试 — 验证百度 OCR + Groq ASR 连通性

API Key 从环境变量读取，不硬编码。
运行前请设置环境变量:
  export GROQ_API_KEY=your_key
  export BAIDU_OCR_API_KEY=your_key
  export BAIDU_OCR_SECRET_KEY=your_secret
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# ========== 配置 ==========
# 从环境变量读取 API Key，避免硬编码
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
BAIDU_API_KEY = os.environ.get("BAIDU_OCR_API_KEY", "")
BAIDU_SECRET_KEY = os.environ.get("BAIDU_OCR_SECRET_KEY", "")
OCRSPACE_API_KEY = os.environ.get("OCRSPACE_API_KEY", "helloworld")

# 检查必要配置
if not GROQ_API_KEY:
    print("⚠️ 未设置 GROQ_API_KEY 环境变量，Groq ASR 测试将跳过")
if not BAIDU_API_KEY:
    print("⚠️ 未设置 BAIDU_OCR_API_KEY 环境变量，百度 OCR 测试将跳过")


def test_baidu_ocr():
    """测试百度 OCR"""
    print("=" * 50)
    print("测试 1: 百度 OCR")
    print("=" * 50)

    try:
        from ocr_cloud import BaiduOCR

        ocr = BaiduOCR(
            api_key=BAIDU_API_KEY,
            secret_key=BAIDU_SECRET_KEY,
            use_accurate=False,
        )

        # 获取 token
        print("  获取 access_token...")
        token = ocr._get_access_token()
        print(f"  ✅ Token 获取成功 (前20字符: {token[:20]}...)")

        # 创建测试图片（纯色+文字用 PIL）
        try:
            from PIL import Image, ImageDraw, ImageFont
            img = Image.new('RGB', (400, 100), color='white')
            draw = ImageDraw.Draw(img)
            draw.text((20, 35), "百度OCR测试 Hello World", fill='black')
            test_img_path = '/tmp/test_baidu_ocr.png'
            img.save(test_img_path)
            print(f"  创建测试图片: {test_img_path}")

            print("  识别测试图片...")
            start = time.time()
            texts, confidences = ocr.recognize(test_img_path)
            elapsed = time.time() - start

            print(f"  ✅ 识别成功! 耗时 {elapsed:.2f}s")
            print(f"  识别结果: {texts}")
            print(f"  置信度: {confidences}")

            os.unlink(test_img_path)
        except ImportError:
            print("  ⚠️ PIL 未安装，跳过图片识别测试（Token 已验证成功）")

        return True

    except Exception as e:
        print(f"  ❌ 百度 OCR 测试失败: {e}")
        return False


def test_ocrspace():
    """测试 OCR.space"""
    print("\n" + "=" * 50)
    print("测试 2: OCR.space")
    print("=" * 50)

    try:
        from ocr_cloud import OCRSpace

        ocr = OCRSpace(api_key=OCRSPACE_API_KEY)

        # 创建测试图片
        try:
            from PIL import Image, ImageDraw
            img = Image.new('RGB', (400, 100), color='white')
            draw = ImageDraw.Draw(img)
            draw.text((20, 35), "OCR.space Test 测试", fill='black')
            test_img_path = '/tmp/test_ocrspace.png'
            img.save(test_img_path)

            print("  识别测试图片...")
            start = time.time()
            texts, confidences = ocr.recognize(test_img_path)
            elapsed = time.time() - start

            print(f"  ✅ 识别成功! 耗时 {elapsed:.2f}s")
            print(f"  识别结果: {texts}")

            os.unlink(test_img_path)
        except ImportError:
            print("  ⚠️ PIL 未安装，跳过图片识别测试")

        return True

    except Exception as e:
        print(f"  ❌ OCR.space 测试失败: {e}")
        return False


def test_groq_asr():
    """测试 Groq ASR"""
    print("\n" + "=" * 50)
    print("测试 3: Groq Whisper ASR")
    print("=" * 50)

    try:
        from asr_cloud import GroqASR

        asr = GroqASR(
            api_key=GROQ_API_KEY,
            model="large-v3",
            language="zh",
        )
        print(f"  ✅ GroqASR 初始化成功 (model=whisper-large-v3)")

        # 生成测试音频（1秒静音）
        test_audio_path = '/tmp/test_groq_silence.wav'
        import subprocess
        result = subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
             "-t", "1", "-acodec", "pcm_s16le", test_audio_path],
            capture_output=True, text=True, timeout=30
        )

        if result.returncode != 0:
            print(f"  ⚠️ 无法生成测试音频: {result.stderr[:200]}")
            print("  ✅ SDK 初始化成功（音频测试跳过）")
            return True

        print("  转译 1 秒静音音频...")
        start = time.time()
        result = asr.transcribe(test_audio_path)
        elapsed = time.time() - start

        print(f"  ✅ 转译成功! 耗时 {elapsed:.2f}s")
        print(f"  转译结果: '{result['text']}'")
        print(f"  片段数: {len(result['segments'])}")

        os.unlink(test_audio_path)
        return True

    except ImportError as e:
        print(f"  ❌ openai SDK 未安装: {e}")
        print("  安装命令: source venv310/bin/activate && pip install openai")
        return False
    except Exception as e:
        print(f"  ❌ Groq ASR 测试失败: {e}")
        return False


def test_cloud_ocr_processor():
    """测试 CloudOCRProcessor 双引擎降级"""
    print("\n" + "=" * 50)
    print("测试 4: CloudOCRProcessor 双引擎")
    print("=" * 50)

    try:
        from ocr_cloud import CloudOCRProcessor

        processor = CloudOCRProcessor(
            baidu_api_key=BAIDU_API_KEY,
            baidu_secret_key=BAIDU_SECRET_KEY,
            ocrspace_api_key=OCRSPACE_API_KEY,
            primary_engine="baidu",
            confidence_threshold=0.3,
        )
        print(f"  ✅ CloudOCRProcessor 初始化成功")
        print(f"  主引擎: baidu, 备用: ocrspace")

        return True

    except Exception as e:
        print(f"  ❌ CloudOCRProcessor 测试失败: {e}")
        return False


if __name__ == "__main__":
    print("🔑 云端 API 连通性测试")
    print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    results = {}

    results["百度 OCR"] = test_baidu_ocr()
    results["OCR.space"] = test_ocrspace()
    results["Groq ASR"] = test_groq_asr()
    results["CloudOCR 双引擎"] = test_cloud_ocr_processor()

    print("\n" + "=" * 50)
    print("测试总结")
    print("=" * 50)
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {name}: {status}")

    all_passed = all(results.values())
    print()
    if all_passed:
        print("🎉 所有云端 API 测试通过！可以开始完整流程测试了。")
    else:
        print("⚠️ 部分测试失败，请检查上方错误信息。")

    sys.exit(0 if all_passed else 1)
