"""
B站视频下载模块
- 通过B站API获取视频信息（标题、UP主、时长等）
- 通过B站API获取视频流URL并下载
- 不依赖yt-dlp的B站extractor（避免412反爬问题）
- 非B站URL仍使用yt-dlp
"""

import os
import re
import json
import time
import urllib.request
import urllib.error
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# B站API请求头
BILIBILI_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    'Referer': 'https://www.bilibili.com/',
    'Accept': 'application/json, text/plain, */*',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    'Origin': 'https://www.bilibili.com',
    'Connection': 'keep-alive',
    'Sec-Fetch-Dest': 'empty',
    'Sec-Fetch-Mode': 'cors',
    'Sec-Fetch-Site': 'same-site',
}


@dataclass
class VideoInfo:
    """视频信息"""
    title: str
    uploader: str
    duration: int        # 秒
    bv_id: str = ""
    av_id: int = 0
    cid: int = 0
    description: str = ""
    view_count: int = 0
    like_count: int = 0
    coin_count: int = 0
    tags: list = field(default_factory=list)
    thumbnail: str = ""
    webpage_url: str = ""
    source: str = "bilibili"  # bilibili / youtube / local

    @property
    def safe_title(self) -> str:
        """生成安全的文件名（去除特殊字符）"""
        title = re.sub(r'[/\\:*?"<>|]', '_', self.title)
        title = re.sub(r'\s+', '_', title)
        return title.strip('_')[:80]  # 限制长度


class BilibiliDownloader:
    """B站视频下载器（基于B站API，不依赖yt-dlp）"""

    def __init__(self, quality: int = 32, cookie: str = ""):
        """
        Args:
            quality: 画质 (16=360P, 32=480P, 64=720P, 80=1080P)
            cookie: B站浏览器 Cookie（用于绕过412反爬，从浏览器开发者工具获取）
        """
        self.quality = quality
        self.cookie = cookie or os.environ.get("BILIBILI_COOKIE", "")

    @staticmethod
    def extract_bv_id(url: str) -> Optional[str]:
        """从URL中提取BV号，支持 b23.tv 短链接自动重定向"""
        # 如果是 b23.tv 短链接，先跟随重定向获取真实 URL
        if 'b23.tv/' in url:
            try:
                import urllib.request
                # 使用 GET 请求 + 自定义 headers 绕过反爬
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
                    'Referer': 'https://www.bilibili.com/',
                }
                req = urllib.request.Request(url, headers=headers)
                resp = urllib.request.urlopen(req, timeout=10)
                real_url = resp.url
                url = real_url
                print(f"  [短链接解析] b23.tv → {url}")
            except Exception as e:
                # 备选：用 curl
                import subprocess
                try:
                    result = subprocess.run(
                        ['curl', '-sIL', '-o', '/dev/null', '-w', '%{url_effective}', url],
                        capture_output=True, text=True, timeout=10
                    )
                    real_url = result.stdout.strip()
                    if real_url and 'bilibili.com' in real_url:
                        url = real_url
                        print(f"  [短链接解析] b23.tv → {url} (via curl)")
                    else:
                        print(f"  [短链接解析] b23.tv 重定向失败: {e}")
                        return None
                except Exception as e2:
                    print(f"  [短链接解析] b23.tv 重定向失败: {e}, curl: {e2}")
                    return None

        patterns = [
            r'BV[0-9A-Za-z]{10}',           # 标准BV号
            r'bilibili\.com/video/(BV[0-9A-Za-z]{10})',
            r'bilibili\.com/video/av(\d+)',  # 旧AV号
            r'b23\.tv/(BV[0-9A-Za-z]{10})',  # 短链接（直接含BV号的罕见情况）
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1) if match.lastindex else match.group(0)
        return None

    @staticmethod
    def is_bilibili_url(url: str) -> bool:
        """判断是否为B站URL"""
        bilibili_patterns = [
            r'bilibili\.com/video/',
            r'b23\.tv/',
            r'bilibili\.com/bangumi/',
        ]
        return any(re.search(p, url) for p in bilibili_patterns)

    def get_video_info(self, url: str) -> VideoInfo:
        """
        通过B站API获取视频信息
        """
        bv_id = self.extract_bv_id(url)
        if not bv_id:
            raise ValueError(f"无法从URL提取BV号: {url}")

        # 处理AV号
        if bv_id.startswith('av'):
            av_num = int(bv_id[2:])
            api_url = f'https://api.bilibili.com/x/web-interface/view?aid={av_num}'
        else:
            api_url = f'https://api.bilibili.com/x/web-interface/view?bvid={bv_id}'

        data = self._api_request(api_url)
        if data.get('code') != 0:
            raise RuntimeError(f"B站API错误: {data.get('message', '未知错误')}")

        v = data['data']
        # 获取标签
        tags = []
        try:
            tag_api = f'https://api.bilibili.com/x/tags/archive/tags?bvid={v["bvid"]}'
            tag_data = self._api_request(tag_api)
            if tag_data.get('code') == 0:
                tags = [t['tag_name'] for t in tag_data.get('data', [])]
        except Exception:
            pass

        return VideoInfo(
            title=v['title'],
            uploader=v['owner']['name'],
            duration=v['duration'],
            bv_id=v.get('bvid', ''),
            av_id=v.get('aid', 0),
            cid=v['cid'],
            description=v.get('desc', ''),
            view_count=v['stat'].get('view', 0),
            like_count=v['stat'].get('like', 0),
            coin_count=v['stat'].get('coin', 0),
            tags=tags,
            thumbnail=v.get('pic', ''),
            webpage_url=f"https://www.bilibili.com/video/{v['bvid']}",
            source='bilibili'
        )

    def get_all_pages(self, bv_id: str) -> list[dict]:
        """
        获取视频所有分P信息

        Returns:
            [{"cid": int, "page": int, "part": str, "duration": int}, ...]
        """
        api_url = f'https://api.bilibili.com/x/web-interface/view?bvid={bv_id}'
        data = self._api_request(api_url, cookie=self.cookie)
        if data.get('code') != 0:
            raise RuntimeError(f"获取视频信息失败: {data.get('message')}")

        pages = data['data'].get('pages', [])
        return [{
            'cid': p['cid'],
            'page': p['page'],
            'part': p.get('part', ''),
            'duration': p.get('duration', 0),
        } for p in pages]

    def get_download_url(self, bv_id: str, cid: int) -> tuple[str, str]:
        """
        获取视频下载URL和扩展名

        Returns:
            (download_url, extension)
        """
        api_url = (
            f'https://api.bilibili.com/x/player/playurl'
            f'?bvid={bv_id}&cid={cid}&fnval=0&qn={self.quality}'
        )
        data = self._api_request(api_url, cookie=self.cookie)
        if data.get('code') != 0:
            raise RuntimeError(f"获取播放地址失败: {data.get('message')}")

        durl = data['data'].get('durl', [])
        if not durl:
            raise RuntimeError("无可用视频流")

        video_url = durl[0]['url']
        # 从URL推断扩展名
        ext = 'mp4'  # B站默认mp4
        return video_url, ext

    def download_video(
        self,
        url: str,
        output_dir: str,
        filename: Optional[str] = None,
        progress_callback=None,
        all_pages: bool = True,
    ) -> tuple[str, VideoInfo]:
        """
        下载B站视频

        Args:
            url: B站视频URL
            output_dir: 输出目录
            filename: 自定义文件名（不含扩展名）
            progress_callback: 进度回调函数(percent, speed)
            all_pages: 是否下载所有分P并合并（默认True）

        Returns:
            (本地文件路径, VideoInfo)
        """
        os.makedirs(output_dir, exist_ok=True)

        # 获取视频信息
        info = self.get_video_info(url)
        if not filename:
            filename = info.safe_title

        if all_pages:
            pages = self.get_all_pages(info.bv_id)
        else:
            pages = [{'cid': info.cid, 'page': 1, 'part': info.title, 'duration': info.duration}]

        if len(pages) <= 1:
            # 单分P，直接下载
            download_url, ext = self.get_download_url(info.bv_id, info.cid)
            output_path = os.path.join(output_dir, f"{filename}.{ext}")
            print(f"[BilibiliDownloader] 下载: {info.title}")
            print(f"  UP主: {info.uploader}")
            print(f"  时长: {info.duration}秒")
            print(f"  画质: {self.quality}")
            print(f"  保存: {output_path}")
            self._download_file(download_url, output_path, progress_callback, cookie=self.cookie)
            file_size = os.path.getsize(output_path)
            print(f"  完成: {file_size / 1024 / 1024:.1f} MB")
            return output_path, info

        # 多分P下载并合并
        print(f"[BilibiliDownloader] 下载多分P视频: {info.title}")
        print(f"  UP主: {info.uploader}")
        print(f"  总时长: {info.duration}秒")
        print(f"  分P数: {len(pages)}")
        print(f"  画质: {self.quality}")

        import tempfile
        tmp_dir = os.path.join(output_dir, "_tmp_pages")
        os.makedirs(tmp_dir, exist_ok=True)

        part_files = []
        for i, page in enumerate(pages):
            p_num = page['page']
            p_part = page['part'][:30] if page['part'] else f'P{p_num}'
            print(f"\n  [P{p_num}/{len(pages)}] {p_part} (cid={page['cid']})")

            download_url, ext = self.get_download_url(info.bv_id, page['cid'])
            part_path = os.path.join(tmp_dir, f"page_{p_num:03d}.{ext}")
            self._download_file(download_url, part_path, progress_callback, cookie=self.cookie)
            part_size = os.path.getsize(part_path)
            print(f"   完成: {part_size / 1024 / 1024:.1f} MB")
            part_files.append(part_path)

        # 用 ffmpeg 合并
        ext = 'mp4'
        output_path = os.path.abspath(os.path.join(output_dir, f"{filename}.{ext}"))

        # 生成 concat list
        concat_list = os.path.join(tmp_dir, "concat.txt")
        with open(concat_list, 'w', encoding='utf-8') as f:
            for pf in part_files:
                abs_path = os.path.abspath(pf)
                f.write(f"file '{abs_path}'\n")

        print(f"\n  [合并] 合并 {len(part_files)} 个分P...")
        import subprocess
        merge_cmd = [
            'ffmpeg', '-y', '-f', 'concat', '-safe', '0',
            '-i', concat_list,
            '-c', 'copy',
            output_path
        ]
        result = subprocess.run(merge_cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError(f"合并分P失败: {result.stderr[:300]}")

        # 清理临时文件
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

        file_size = os.path.getsize(output_path)
        print(f"  合并完成: {output_path} ({file_size / 1024 / 1024:.1f} MB)")

        return output_path, info

    def _api_request(self, url: str, cookie: str = None) -> dict:
        """发送B站API请求"""
        headers = dict(BILIBILI_HEADERS)
        if cookie:
            headers['Cookie'] = cookie
        req = urllib.request.Request(url, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=15)
            return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            if e.code == 412:
                raise RuntimeError(
                    "B站返回412（反爬）。\n"
                    "解决方案：\n"
                    "  1. 等待几分钟后重试\n"
                    "  2. 使用 --cookies 参数传入浏览器Cookie\n"
                    "  3. 先用本地视频文件模式处理"
                )
            raise

    @staticmethod
    def _download_file(url: str, output_path: str, progress_callback=None, cookie: str = "", max_retries: int = 3):
        """下载文件并显示进度，支持断点续传和重试"""
        headers = dict(BILIBILI_HEADERS)
        if cookie:
            headers['Cookie'] = cookie

        for attempt in range(max_retries):
            try:
                # 检查是否已有部分下载（断点续传）
                existing_size = 0
                if os.path.exists(output_path):
                    existing_size = os.path.getsize(output_path)
                    if existing_size > 0:
                        print(f"    [断点续传] 已下载 {existing_size/1024/1024:.1f}MB，继续...")

                req_headers = dict(headers)
                if existing_size > 0:
                    req_headers['Range'] = f'bytes={existing_size}-'

                req = urllib.request.Request(url, headers=req_headers)

                with urllib.request.urlopen(req, timeout=300) as resp:
                    total = int(resp.headers.get('Content-Length', 0))
                    # 如果是续传，total 是剩余大小，需要加上已下载的
                    if existing_size > 0 and resp.status == 206:
                        total += existing_size
                    elif existing_size > 0 and resp.status == 200:
                        # 服务器不支持续传，从头开始
                        existing_size = 0
                        if os.path.exists(output_path):
                            os.remove(output_path)

                    downloaded = existing_size
                    start_time = time.time()
                    chunk_size = 8192

                    mode = 'ab' if existing_size > 0 and resp.status == 206 else 'wb'
                    with open(output_path, mode) as f:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)

                            if total > 0:
                                percent = downloaded / total * 100
                                elapsed = time.time() - start_time
                                speed = (downloaded - existing_size) / elapsed if elapsed > 0 else 0
                                bar_len = 30
                                filled = int(bar_len * downloaded / total)
                                bar = '█' * filled + '░' * (bar_len - filled)
                                print(
                                    f"\r  [{bar}] {percent:.1f}% "
                                    f"{downloaded/1024/1024:.1f}/{total/1024/1024:.1f}MB "
                                    f"{speed/1024/1024:.1f}MB/s",
                                    end='', flush=True
                                )
                                if progress_callback:
                                    progress_callback(percent, speed)

                print()  # 换行
                return  # 成功，退出重试循环

            except (urllib.error.URLError, ConnectionResetError, OSError) as e:
                if attempt < max_retries - 1:
                    wait = 5 * (attempt + 1)
                    print(f"\n  ⚠ 下载中断 ({e})，{wait}秒后重试 ({attempt+1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"下载失败（已重试{max_retries}次）: {e}")


class UniversalDownloader:
    """通用下载器：B站用API，其他用yt-dlp"""

    def __init__(self, quality: int = 32, ytdlp_path: str = "yt-dlp", cookie: str = ""):
        self.bilibili = BilibiliDownloader(quality=quality, cookie=cookie)
        self.ytdlp_path = ytdlp_path

    def download(
        self,
        url: str,
        output_dir: str = "downloads",
        filename: Optional[str] = None,
        all_pages: bool = True,
    ) -> tuple[str, VideoInfo]:
        """
        智能下载：B站走API，其他走yt-dlp

        Returns:
            (本地文件路径, VideoInfo)
        """
        if BilibiliDownloader.is_bilibili_url(url):
            return self.bilibili.download_video(url, output_dir, filename, all_pages=all_pages)
        else:
            return self._download_ytdlp(url, output_dir, filename)

    def get_info(self, url: str) -> VideoInfo:
        """获取视频信息"""
        if BilibiliDownloader.is_bilibili_url(url):
            return self.bilibili.get_video_info(url)
        else:
            return self._get_info_ytdlp(url)

    def _download_ytdlp(
        self, url: str, output_dir: str, filename: Optional[str]
    ) -> tuple[str, VideoInfo]:
        """使用yt-dlp下载（非B站视频）"""
        import subprocess

        os.makedirs(output_dir, exist_ok=True)
        out_template = os.path.join(output_dir, '%(title)s.%(ext)s')
        if filename:
            out_template = os.path.join(output_dir, f'{filename}.%(ext)s')

        cmd = [
            self.ytdlp_path,
            '--no-playlist',
            '-o', out_template,
            '--no-overwrites',
            url
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"yt-dlp下载失败: {result.stderr[:300]}")

        # 获取下载的文件路径
        for line in result.stdout.split('\n'):
            if '[download] Destination:' in line:
                filepath = line.split('Destination:')[1].strip()
                break
            elif line.startswith('[download]') and line.endswith('has already been downloaded'):
                filepath = line.replace('[download]', '').replace('has already been downloaded', '').strip()
                break
        else:
            # 尝试从输出目录找最新文件
            files = sorted(Path(output_dir).iterdir(), key=lambda f: f.stat().st_mtime, reverse=True)
            filepath = str(files[0]) if files else None

        # 获取视频信息
        info = self._get_info_ytdlp(url)
        return filepath, info

    def _get_info_ytdlp(self, url: str) -> VideoInfo:
        """使用yt-dlp获取视频信息"""
        import subprocess, json as _json

        cmd = [self.ytdlp_path, '--dump-json', '--no-download', url]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"yt-dlp信息获取失败: {result.stderr[:200]}")

        data = _json.loads(result.stdout.split('\n')[0])
        return VideoInfo(
            title=data.get('title', 'Unknown'),
            uploader=data.get('uploader', data.get('channel', 'Unknown')),
            duration=int(data.get('duration', 0)),
            description=data.get('description', '')[:200],
            view_count=data.get('view_count', 0),
            thumbnail=data.get('thumbnail', ''),
            webpage_url=data.get('webpage_url', url),
            source=data.get('extractor', 'unknown'),
        )
