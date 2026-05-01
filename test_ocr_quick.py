#!/usr/bin/env python3
"""快速测试 OCR 端到端效果"""
import sys, os
sys.path.insert(0, 'src')

video_path = 'output_test/videos/🚀Hermes_Agent高级玩法！微信扫码即用+LLM_Wiki知识库+Obsidian图谱，AI知识管理终极方案！人人都可以打造自己的数据飞轮！.mp4'
wav_path = 'output_test/audio.wav'
asr_path = 'output_test/asr_result.txt'
frames_dir = 'output_test/frames'
ocr_path = 'output_test/ocr_result.txt'

# Step 1: 提取音频
print('[1/4] 提取音频...')
from audio_processor import AudioProcessor
ap = AudioProcessor()
ap.extract_audio(video_path, wav_path)
print(f'  音频: {os.path.getsize(wav_path)} bytes')

# Step 2: ASR
print('[2/4] ASR 转写...')
from transcribe import WhisperTranslator
wt = WhisperTranslator(model_path='models/ggml-base.bin')
result = wt.transcribe(wav_path)
asr_text = result.get('text', '')
with open(asr_path, 'w') as f:
    f.write(asr_text)
print(f'  ASR 完成: {len(asr_text)} 字符')

# Step 3: 帧提取
print('[3/4] 帧提取...')
from video_frame_extractor import VideoFrameExtractor
vfe = VideoFrameExtractor()
frames = vfe.extract_frames_dedup(video_path, frames_dir, interval=5, max_frames=30)
print(f'  提取帧数: {len(frames)}')
frame_paths = [f[0] for f in frames]
for i, (fp, ts) in enumerate(frames[:5]):
    print(f'  frame[{i}]: {ts:.1f}s -> {fp}')

# Step 4: OCR
print('[4/4] OCR 识别...')
from ocr_processor import OCRProcessor, save_ocr_results
ocr = OCRProcessor()
results = ocr.recognize_frames(frame_paths, confidence_threshold=0.3)
ocr_texts = [r.text for r in results if r.text and r.text.strip()]
with open(ocr_path, 'w') as f:
    f.write('\n'.join(ocr_texts))
print(f'  OCR 结果: {len(results)} 条, 有效文本: {len(ocr_texts)} 条')
for i, r in enumerate(results[:10]):
    print(f'  OCR[{i}]: conf={r.avg_confidence():.2f} text="{r.text[:80] if r.text else ""}"')

print('\n=== DONE ===')
