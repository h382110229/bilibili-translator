#!/usr/bin/env python3
"""直接测试 OCR 部分"""
import sys, os, time
sys.path.insert(0, '/Users/hawk/Github/HawkNote/bilibili-translator')

from src.video_frame_extractor import VideoFrameExtractor
from src.ocr_cloud import CloudOCRProcessor

video_path = 'output_test_full/videos/【AI教程】目前B站最全最细的Hermes_Agent全套教程，从入门到项目实战彻底讲透，比付费效果强百倍，少走99%弯路！存下吧，很难找全！.mp4'
output_dir = 'output_test_ocr_direct'

# Step 1: 提取帧（间隔60秒，减少帧数）
print('=== Step 1: 提取视频帧 ===')
extractor = VideoFrameExtractor()
frames_dir = os.path.join(output_dir, 'frames')
frames = extractor.extract_frames(video_path, frames_dir, interval=60, quality=3)
print(f'提取到 {len(frames)} 帧')

if not frames:
    print('没有提取到帧，退出')
    sys.exit(1)

# Step 2: OCR 识别（只测前5帧）
print(f'\n=== Step 2: OCR 识别（前5帧）===')
ocr = CloudOCRProcessor(
    baidu_api_key=os.environ.get('BAIDU_OCR_API_KEY', ''),
    baidu_secret_key=os.environ.get('BAIDU_OCR_SECRET_KEY', ''),
    primary_engine='baidu',
)

test_frames = frames[:5]
t0 = time.time()
results = ocr.recognize_frames(test_frames, interval=60, max_workers=3)
t1 = time.time()

print(f'\nOCR 完成: {len(results)}/{len(test_frames)} 帧有文字, 耗时 {t1-t0:.1f}s')
for r in results:
    print(f'  [{r.timestamp:.0f}s] engine={r.engine} texts={r.texts} conf={r.avg_confidence:.2f}')

# Step 3: 全量 OCR
print(f'\n=== Step 3: 全量 OCR（{len(frames)} 帧）===')
t2 = time.time()
all_results = ocr.recognize_frames(frames, interval=60, max_workers=5)
t3 = time.time()

print(f'\n全量 OCR 完成: {len(all_results)}/{len(frames)} 帧有文字, 耗时 {t3-t2:.1f}s')
print(f'总耗时: {t3-t0:.1f}s')
