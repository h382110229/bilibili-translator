#!/usr/bin/env python3
"""
B站视频AI转译系统 - Web UI 原型
一键启动: python3 web_ui.py

功能:
- 单视频URL转译
- 批量URL上传
- 任务队列状态
- 历史记录浏览
- 实时日志输出
"""

import os
import sys
import json
import subprocess
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template_string, request, jsonify, redirect, url_for

# ── 配置 ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
CACHE_DIR = BASE_DIR / ".cache"
OBSIDIAN_DIR = Path(os.environ.get("OBSIDIAN_VAULT", str(Path.home() / "Github/HawkNote"))) / "学习资源" / "B站视频笔记自动化"
PORT = 18080

app = Flask(__name__)

# 任务状态存储（内存中，重启丢失）
tasks = {}
task_lock = threading.Lock()
task_counter = 0

# ── HTML 模板 ──────────────────────────────────────────
INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🎬 B站视频AI转译系统</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f0f23; color: #e0e0e0; min-height: 100vh; }
  .header { background: linear-gradient(135deg, #1a1a3e 0%, #2d1b69 100%);
            padding: 20px 40px; border-bottom: 2px solid #6c5ce7; }
  .header h1 { font-size: 24px; color: #a29bfe; }
  .header p { color: #74b9ff; margin-top: 4px; font-size: 14px; }
  .container { max-width: 1200px; margin: 0 auto; padding: 30px 20px; }
  .card { background: #1a1a3e; border-radius: 12px; padding: 24px; margin-bottom: 20px;
          border: 1px solid #2d2d5e; }
  .card h2 { color: #a29bfe; margin-bottom: 16px; font-size: 18px; }
  input[type="text"], textarea { width: 100%; padding: 12px 16px; border-radius: 8px;
    border: 1px solid #3d3d6e; background: #0f0f23; color: #e0e0e0; font-size: 14px; }
  textarea { min-height: 120px; resize: vertical; font-family: monospace; }
  input:focus, textarea:focus { outline: none; border-color: #6c5ce7; }
  .btn { padding: 10px 24px; border: none; border-radius: 8px; cursor: pointer;
         font-size: 14px; font-weight: 600; transition: all .2s; margin-right: 8px; }
  .btn-primary { background: #6c5ce7; color: white; }
  .btn-primary:hover { background: #5a4bd6; }
  .btn-secondary { background: #2d2d5e; color: #a29bfe; }
  .btn-danger { background: #d63031; color: white; }
  .form-row { margin-bottom: 16px; }
  .form-row label { display: block; margin-bottom: 6px; color: #74b9ff; font-size: 13px; }
  .options { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 16px; }
  .options label { display: flex; align-items: center; gap: 6px; color: #b2bec3; font-size: 13px; cursor: pointer; }
  .task-list { list-style: none; }
  .task-item { background: #0f0f23; border-radius: 8px; padding: 16px; margin-bottom: 10px;
               border-left: 4px solid #6c5ce7; }
  .task-item.running { border-left-color: #00b894; }
  .task-item.done { border-left-color: #00cec9; }
  .task-item.error { border-left-color: #d63031; }
  .task-title { font-weight: 600; color: #dfe6e9; margin-bottom: 4px; word-break: break-all; }
  .task-meta { font-size: 12px; color: #636e72; }
  .task-log { font-family: monospace; font-size: 11px; color: #b2bec3; margin-top: 8px;
              max-height: 200px; overflow-y: auto; background: #0a0a1a; padding: 8px;
              border-radius: 4px; white-space: pre-wrap; }
  .status-badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .status-running { background: #00b89433; color: #00b894; }
  .status-done { background: #00cec933; color: #00cec9; }
  .status-error { background: #d6303133; color: #d63031; }
  .status-pending { background: #636e7233; color: #636e72; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .history-item { padding: 8px 0; border-bottom: 1px solid #2d2d5e; font-size: 13px; }
  .history-item:last-child { border-bottom: none; }
  .history-item a { color: #74b9ff; text-decoration: none; }
  .history-item a:hover { text-decoration: underline; }
  .empty { color: #636e72; text-align: center; padding: 40px; font-size: 14px; }
  @media (max-width: 768px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="header">
  <h1>🎬 B站视频AI转译系统</h1>
  <p>自动下载 → Whisper ASR → OCR → LLM结构化 → Obsidian归档</p>
</div>
<div class="container">

  <!-- 单视频 -->
  <div class="grid-2">
    <div class="card">
      <h2>📺 单视频转译</h2>
      <form id="singleForm" onsubmit="return submitSingle()">
        <div class="form-row">
          <label>视频URL (B站/YouTube等)</label>
          <input type="text" id="url" placeholder="https://www.bilibili.com/video/BV..." required>
        </div>
        <div class="options">
          <label><input type="checkbox" id="no_ocr"> 跳过OCR</label>
          <label><input type="checkbox" id="no_llm"> 跳过LLM</label>
          <label><input type="checkbox" id="no_filter"> 跳过过滤</label>
          <label><input type="checkbox" id="keep_video"> 保留视频</label>
        </div>
        <button type="submit" class="btn btn-primary">🚀 开始转译</button>
        <a href="/history" class="btn btn-secondary">📋 历史记录</a>
      </form>
    </div>

    <!-- 批量 -->
    <div class="card">
      <h2>📋 批量转译</h2>
      <form id="batchForm" onsubmit="return submitBatch()">
        <div class="form-row">
          <label>URL列表（每行一个URL，#开头为注释）</label>
          <textarea id="batch_urls" placeholder="# 我的视频列表
https://www.bilibili.com/video/BV1xxx
https://www.bilibili.com/video/BV2xxx"></textarea>
        </div>
        <div class="form-row">
          <label>间隔秒数</label>
          <input type="text" id="delay" value="10" style="width:80px">
        </div>
        <button type="submit" class="btn btn-primary">🚀 批量开始</button>
      </form>
    </div>
  </div>

  <!-- 任务队列 -->
  <div class="card">
    <h2>⚡ 任务队列 <button class="btn btn-secondary" onclick="refreshTasks()" style="float:right;font-size:12px;padding:4px 12px">刷新</button></h2>
    <div id="taskList">
      <div class="empty">暂无任务</div>
    </div>
  </div>

</div>

<script>
function submitSingle() {
  const url = document.getElementById('url').value.trim();
  if (!url) return false;
  const body = {
    url,
    no_ocr: document.getElementById('no_ocr').checked,
    no_llm: document.getElementById('no_llm').checked,
    no_filter: document.getElementById('no_filter').checked,
    keep_video: document.getElementById('keep_video').checked,
  };
  fetch('/api/start', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) })
    .then(r => r.json()).then(d => { if(d.ok) { refreshTasks(); document.getElementById('url').value = ''; } else alert(d.error); });
  return false;
}
function submitBatch() {
  const urls = document.getElementById('batch_urls').value.trim();
  if (!urls) return false;
  const body = {
    urls: urls.split('\\n').map(l => l.trim()).filter(l => l && !l.startsWith('#')),
    delay: parseInt(document.getElementById('delay').value) || 10,
  };
  fetch('/api/start_batch', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) })
    .then(r => r.json()).then(d => { if(d.ok) { refreshTasks(); document.getElementById('batch_urls').value = ''; } else alert(d.error); });
  return false;
}
function refreshTasks() {
  fetch('/api/tasks').then(r => r.json()).then(data => {
    const el = document.getElementById('taskList');
    if (!data.tasks || data.tasks.length === 0) { el.innerHTML = '<div class="empty">暂无任务</div>'; return; }
    el.innerHTML = data.tasks.map(t => `
      <div class="task-item ${t.status}">
        <div class="task-title">${t.url}</div>
        <div class="task-meta">
          <span class="status-badge status-${t.status}">${t.status}</span>
          · ${t.created_at}
          ${t.obs_path ? '· <a href="file://' + t.obs_path + '" style="color:#74b9ff">📄 打开笔记</a>' : ''}
        </div>
        ${t.log ? `<div class="task-log">${t.log.slice(-2000)}</div>` : ''}
      </div>
    `).join('');
  });
}
setInterval(refreshTasks, 3000);
refreshTasks();
</script>
</body>
</html>
"""

HISTORY_HTML = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>📋 转译历史</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f0f23; color: #e0e0e0; padding: 40px; }
  h1 { color: #a29bfe; margin-bottom: 20px; }
  .back { color: #74b9ff; text-decoration: none; font-size: 14px; }
  .list { background: #1a1a3e; border-radius: 12px; padding: 20px; max-width: 900px; }
  .item { padding: 12px 0; border-bottom: 1px solid #2d2d5e; display: flex; justify-content: space-between; align-items: center; }
  .item:last-child { border-bottom: none; }
  .item a { color: #74b9ff; text-decoration: none; }
  .item a:hover { text-decoration: underline; }
  .item .size { color: #636e72; font-size: 12px; }
</style>
</head>
<body>
<a href="/" class="back">← 返回首页</a>
<h1>📋 转译历史</h1>
<div class="list">
{% if files %}
  {% for f in files %}
  <div class="item">
    <a href="file://{{ f.path }}">{{ f.name }}</a>
    <span class="size">{{ f.size }} · {{ f.mtime }}</span>
  </div>
  {% endfor %}
{% else %}
  <p style="color:#636e72;text-align:center;padding:40px">暂无转译记录</p>
{% endif %}
</div>
</body>
</html>
"""

# ── 后台任务执行 ───────────────────────────────────────

def run_auto_archive(task_id, url, **kwargs):
    """在后台线程中执行 auto_archive"""
    cmd = [
        sys.executable, str(BASE_DIR / "auto_archive.py"),
        "--url", url,
        "--output", str(OUTPUT_DIR / f"task_{task_id}"),
    ]
    if kwargs.get("no_ocr"): cmd.append("--no-ocr")
    if kwargs.get("no_llm"): cmd.append("--no-llm")
    if kwargs.get("no_filter"): cmd.append("--no-filter")
    if kwargs.get("keep_video"): cmd.append("--keep-video")

    _run_subprocess(task_id, cmd)

def run_batch(task_id, urls, delay=10):
    """批量模式：写入临时URL文件后执行"""
    tmp_file = OUTPUT_DIR / f"task_{task_id}_urls.txt"
    OUTPUT_DIR.mkdir(exist_ok=True)
    tmp_file.write_text("\n".join(urls), encoding="utf-8")

    cmd = [
        sys.executable, str(BASE_DIR / "auto_archive.py"),
        "--batch-file", str(tmp_file),
        "--output", str(OUTPUT_DIR / f"task_{task_id}"),
        "--delay", str(delay),
    ]

    _run_subprocess(task_id, cmd)

def _run_subprocess(task_id, cmd):
    """执行子进程并实时捕获输出"""
    log_lines = []
    try:
        with task_lock:
            tasks[task_id]["status"] = "running"
            tasks[task_id]["cmd"] = " ".join(cmd)

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        with task_lock:
            tasks[task_id]["pid"] = proc.pid

        for line in proc.stdout:
            line = line.rstrip()
            log_lines.append(line)
            with task_lock:
                if task_id in tasks:
                    tasks[task_id]["log"] = "\n".join(log_lines[-200:])

        proc.wait()

        # 查找生成的 Obsidian 文件
        obs_path = None
        if OBSIDIAN_DIR.exists():
            recent = sorted(OBSIDIAN_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
            if recent:
                obs_path = str(recent[0])

        with task_lock:
            if task_id in tasks:
                tasks[task_id]["status"] = "done" if proc.returncode == 0 else "error"
                tasks[task_id]["returncode"] = proc.returncode
                tasks[task_id]["obs_path"] = obs_path
                tasks[task_id]["log"] = "\n".join(log_lines[-200:])

    except Exception as e:
        with task_lock:
            if task_id in tasks:
                tasks[task_id]["status"] = "error"
                tasks[task_id]["log"] = f"Exception: {e}"

# ── 路由 ──────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

@app.route("/history")
def history():
    files = []
    if OBSIDIAN_DIR.exists():
        for f in sorted(OBSIDIAN_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            stat = f.stat()
            size_kb = stat.st_size // 1024
            mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M")
            files.append({"name": f.name, "path": str(f), "size": f"{size_kb}KB", "mtime": mtime})
    return render_template_string(HISTORY_HTML, files=files[:50])

@app.route("/api/start", methods=["POST"])
def api_start():
    global task_counter
    data = request.json
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"ok": False, "error": "URL不能为空"})

    with task_lock:
        task_counter += 1
        tid = task_counter
        tasks[tid] = {
            "id": tid, "url": url, "status": "pending",
            "created_at": datetime.now().strftime("%H:%M:%S"),
            "log": "", "obs_path": None,
        }

    kwargs = {
        "no_ocr": data.get("no_ocr", False),
        "no_llm": data.get("no_llm", False),
        "no_filter": data.get("no_filter", False),
        "keep_video": data.get("keep_video", False),
    }
    t = threading.Thread(target=run_auto_archive, args=(tid, url), kwargs=kwargs, daemon=True)
    t.start()

    return jsonify({"ok": True, "task_id": tid})

@app.route("/api/start_batch", methods=["POST"])
def api_start_batch():
    global task_counter
    data = request.json
    urls = data.get("urls", [])
    delay = int(data.get("delay", 10))
    if not urls:
        return jsonify({"ok": False, "error": "URL列表为空"})

    with task_lock:
        task_counter += 1
        tid = task_counter
        tasks[tid] = {
            "id": tid, "url": f"批量({len(urls)}个视频)", "status": "pending",
            "created_at": datetime.now().strftime("%H:%M:%S"),
            "log": "", "obs_path": None,
        }

    t = threading.Thread(target=run_batch, args=(tid, urls, delay), daemon=True)
    t.start()

    return jsonify({"ok": True, "task_id": tid})

@app.route("/api/tasks")
def api_tasks():
    with task_lock:
        task_list = sorted(tasks.values(), key=lambda t: t["id"], reverse=True)
    return jsonify({"tasks": task_list[:20]})

@app.route("/api/kill/<int:task_id>", methods=["POST"])
def api_kill(task_id):
    import signal
    with task_lock:
        t = tasks.get(task_id)
        if t and t.get("pid"):
            try:
                os.kill(t["pid"], signal.SIGTERM)
                t["status"] = "error"
                t["log"] += "\n[已手动终止]"
                return jsonify({"ok": True})
            except ProcessLookupError:
                return jsonify({"ok": False, "error": "进程已结束"})
    return jsonify({"ok": False, "error": "任务不存在"})

# ── 启动 ──────────────────────────────────────────────

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"🚀 B站视频AI转译 Web UI 启动")
    print(f"   访问: http://localhost:{PORT}")
    print(f"   Ctrl+C 停止")
    app.run(host="0.0.0.0", port=PORT, debug=False)
