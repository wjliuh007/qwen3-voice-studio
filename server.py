#!/usr/bin/env python3
"""Local Qwen3-TTS studio. Uses the already installed MLX-Audio CLI."""
import argparse
import asr  # ASR_V1
import subtitle_alignment  # SUBTITLE_ALIGNMENT_V4
import voice_analysis  # VOICE_ANALYSIS_V3
import importlib.util
import json
import mimetypes
import os
import queue
import re
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit, quote

ROOT = Path(__file__).resolve().parent
MODES = {'preset': 'CustomVoice', 'design': 'VoiceDesign', 'clone': 'Base'}
VOICES = 'Vivian Serena Uncle_Fu Dylan Eric Ryan Aiden Ono_Anna Sohee'.split()
LANGS = 'Chinese English Japanese Korean German French Russian Portuguese Spanish Italian Auto'.split()
FORMATS = {'wav': 'audio/wav', 'mp3': 'audio/mpeg', 'flac': 'audio/flac'}
ID_RE = re.compile(r'^[0-9a-f]{32}$')
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.RLock()
JOBS = {}
TASKS = queue.Queue()
ACTIVE = None
STOPPING = False
OUT = ROOT / 'outputs'
PORT = 8766


def now():
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def persist(job):
    path = OUT / job['id'] / 'metadata.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def update(job, **kw):
    with LOCK:
        job.update(kw)
        persist(job)


def text_field(data, key, maxlen=10000, required=True):
    value = data.get(key, '')
    if not isinstance(value, str) or len(value) > maxlen or '\x00' in value:
        raise ValueError(f'{key} 内容不合法或过长')
    if required and not value.strip():
        raise ValueError(f'{key} 不能为空')
    return value.strip() if key != 'text' else value


def choice(data, key, allowed):
    v = data.get(key)
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f'{key} 参数不合法')
    return v


def flag(data, key, default=False):
    v = data.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f'{key} 必须为布尔值')
    return v


def local_file(value, allowed, maxbytes):
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if not p.is_file() or p.suffix.lower() not in allowed:
        raise ValueError(f'参考文件不存在或格式不支持：{p}')
    if p.stat().st_size > maxbytes:
        raise ValueError('参考文件过大')
    return p


def make_job(data):
    if not isinstance(data, dict):
        raise ValueError('请求必须为 JSON 对象')
    mode = choice(data, 'mode', MODES)
    precision = choice(data, 'precision', ('bf16', '8bit', '4bit'))
    lang = choice(data, 'language', LANGS)
    fmt = choice(data, 'format', FORMATS)
    playback = choice(data, 'playback', ('save', 'play', 'stream'))
    name = text_field(data, 'name', 70)
    if name in ('.', '..') or name.startswith('.') or re.search(r'[\\/:*?"<>|\x00-\x1f\x7f]', name) or len(name.encode('utf-8')) > 180:
        raise ValueError('名称不可包含路径分隔符、控制字符或特殊文件名字符')
    text = text_field(data, 'text', 12000)
    speed = data.get('speed', 1)
    if isinstance(speed, bool) or not isinstance(speed, (float, int)) or not 0.5 <= speed <= 2:
        raise ValueError('语速须在 0.5–2.0 之间')
    style = text_field(data, 'style', 4000, mode == 'design') if mode != 'clone' else ''
    speaker = choice(data, 'speaker', VOICES) if mode == 'preset' else ''
    ref_audio, ref_text = '', ''
    if mode == 'clone':
        ref_audio = str(local_file(text_field(data, 'refAudio', 4096), {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aiff', '.aif'}, 100*1024*1024))
        if choice(data, 'refType', ('file', 'text')) == 'file':
            ref_text = local_file(text_field(data, 'refFile', 4096), {'.txt'}, 128*1024).read_text(encoding='utf-8-sig').strip()
            if not ref_text or '\x00' in ref_text or len(ref_text) > 12000:
                raise ValueError('参考文本为空或过长')
        else:
            ref_text = text_field(data, 'refText', 12000)
    interval = data.get('interval', '0.32')
    if playback == 'stream' and interval not in ('0.16','0.32','0.64','1.0','2.0'):
        raise ValueError('流式间隔不合法')
    offline, quiet, join = flag(data, 'offline'), flag(data, 'quiet'), flag(data, 'join', True)
    jid = uuid.uuid4().hex
    directory = OUT / jid
    model = f'mlx-community/Qwen3-TTS-12Hz-1.7B-{MODES[mode]}-{precision}'
    # Use argument arrays, never execute a browser-supplied shell command.
    args = [sys.executable, '-u', '-m', 'mlx_audio.tts.generate', '--model', model, '--text='+text]
    if speaker:
        args += ['--voice', speaker]
    if style:
        args += ['--instruct='+style]
    if ref_audio:
        args += ['--ref_audio', ref_audio, '--ref_text='+ref_text]
    args += ['--lang_code', lang]
    if speed != 1:
        args += ['--speed', str(speed)]
    args += ['--output_path', str(directory), '--file_prefix='+name, '--audio_format', fmt]
    if join:
        args.append('--join_audio')
    # "play" is browser playback after completion; streaming is server-Mac speaker playback.
    if playback == 'stream':
        args += ['--stream', '--streaming_interval', interval, '--save', '--play']
    env = {'HF_HUB_OFFLINE': '1'} if offline else {}
    if quiet:
        env['TRANSFORMERS_VERBOSITY'] = 'error'
    job = dict(id=jid, name=name, mode=mode, model=model, precision=precision, language=lang,
               text=text, style=style, speaker=speaker, refAudio=ref_audio, refText=ref_text,
               speed=speed, format=fmt, playback=playback, join=join, interval=interval,
               offline=offline, quiet=quiet, env=env, args=args,
               command=' '.join([f'{k}={shlex.quote(v)}' for k,v in env.items()] + [shlex.join(args)]),
               status='queued', created_at=now(), started_at=None, finished_at=None,
               elapsed=None, files=[], error='', favorite=False)
    subtitle_alignment.options(data, job)
    with LOCK:
        directory.mkdir(parents=True, exist_ok=False)
        persist(job)
        JOBS[jid] = job
        TASKS.put(jid)
    return job


def worker():
    global ACTIVE
    while True:
        jid = TASKS.get()
        if isinstance(jid, tuple):
            handler = {'voice_analysis': voice_analysis, 'asr': asr}.get(jid[0])
            try:
                if handler:
                    handler.run(sys.modules[__name__], jid[1])
            finally:
                TASKS.task_done()
            continue
        try:
            with LOCK:
                job = JOBS[jid]
                if STOPPING:
                    update(job, status='interrupted', finished_at=now(), error='服务已关闭')
                    continue
                update(job, status='running', started_at=now())
            start = time.monotonic()
            directory = OUT / jid
            with (directory / 'generation.log').open('wb') as log:
                with LOCK:
                    if STOPPING:
                        raise RuntimeError('服务已关闭')
                    proc = subprocess.Popen(job['args'], cwd=ROOT, env={**os.environ, **job['env'], 'PYTHONUNBUFFERED':'1'}, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    ACTIVE = proc
                rc = proc.wait()
            files = []
            for p in sorted(directory.iterdir()):
                if p.is_file() and not p.is_symlink() and p.suffix.lower() == '.'+job['format'] and p.stat().st_size > 0:
                    files.append({'name': p.name, 'size': p.stat().st_size, 'url': f'/api/audio/{jid}/{quote(p.name)}', 'path': str(p)})
            ok = rc == 0 and bool(files)
            if ok:
                subtitle_alignment.after_tts(sys.modules[__name__], job, files)
            elif job.get("alignment"):
                update(job, alignment=dict(status="failed", stage="语音合成失败，未执行字幕对齐", files=[], error="", warnings=[]))
            update(job, status='done' if ok else 'failed', finished_at=now(), elapsed=round(time.monotonic()-start, 2), files=files if ok else [], error='' if ok else f'生成未成功（退出码 {rc}）；请查看日志。')
        except Exception as e:
            update(job, status='failed', finished_at=now(), error=str(e))
        finally:
            with LOCK:
                ACTIVE = None
            TASKS.task_done()


def restore():
    for p in OUT.glob('*/metadata.json'):
        if not ID_RE.fullmatch(p.parent.name):
            continue
        try:
            job = json.loads(p.read_text(encoding='utf-8'))
            if job['id'] != p.parent.name:
                continue
            if job['status'] in ('queued', 'running'):
                if job.get('alignment', {}).get('status') in ('queued', 'running'):
                    job['alignment'].update(status='failed', stage='服务重启，对齐中断', error='请重新生成')
                job.update(status='interrupted', finished_at=now(), error='上次服务退出，任务未完成；可重新提交。')
                persist(job)
            for f in job.get('files', []):
                f['path'] = str(p.parent / f['name'])
                f['url'] = f"/api/audio/{job['id']}/{quote(f['name'])}"
            JOBS[job['id']] = job
        except Exception as e:
            print(f'跳过无法读取的记录 {p}: {e}', file=sys.stderr)


def log_tail(jid):
    p = OUT / jid / 'generation.log'
    if not p.is_file():
        return ''
    with p.open('rb') as f:
        f.seek(max(0, p.stat().st_size - 16000))
        return re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', f.read().decode('utf-8', errors='replace')).replace('\r','\n')


def public(job, detail=False):
    result = {k:v for k,v in job.items() if k not in ('args','env')}
    if detail:
        result['log'] = log_tail(job['id'])
    return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def common(self):
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')

    def reply(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.common()
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def allowed(self, write=False):
        hosts = {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}
        host = self.headers.get('Host','')
        if host not in hosts or (self.headers.get('Origin') and self.headers['Origin'] != 'http://'+host) or self.headers.get('Sec-Fetch-Site') == 'cross-site':
            self.reply(403, {'error':'仅允许本地同源访问'}); return False
        if write and not secrets.compare_digest(self.headers.get('X-Studio-Token',''), TOKEN):
            self.reply(403, {'error':'请求令牌无效，请刷新页面'}); return False
        return True

    def send_file(self, p, mime, ranges=False):
        size = p.stat().st_size
        lo, hi, status = 0, size-1, 200
        header = self.headers.get('Range') if ranges else None
        if header:
            m = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
            if m and (m[1] or m[2]):
                if m[1]:
                    lo = int(m[1]); hi = min(int(m[2]), size-1) if m[2] else size-1
                else:
                    lo = max(0,size-int(m[2])); hi = size-1
                if lo <= hi and lo < size:
                    status = 206
                else:
                    m = None
            else:
                m = None
            if not m:
                self.send_response(416); self.common(); self.send_header('Content-Range', f'bytes */{size}'); self.send_header('Content-Length','0'); self.end_headers(); return
        self.send_response(status); self.common(); self.send_header('Content-Type',mime)
        self.send_header('Content-Length', str(max(0,hi-lo+1)))
        if ranges:
            self.send_header('Accept-Ranges','bytes')
        if status == 206:
            self.send_header('Content-Range',f'bytes {lo}-{hi}/{size}')
        self.end_headers()
        if self.command != 'HEAD':
            with p.open('rb') as f:
                f.seek(lo); remaining = max(0,hi-lo+1)
                while remaining:
                    buf = f.read(min(remaining,65536))
                    if not buf: break
                    self.wfile.write(buf); remaining -= len(buf)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.allowed(): return
        if voice_analysis.route_get(self, sys.modules[__name__]): return
        if asr.route_get(self, sys.modules[__name__]): return
        if subtitle_alignment.route_get(self, sys.modules[__name__]): return
        path = urlsplit(self.path).path
        try:
            if path in ('/', '/index.html'):
                self.send_file(ROOT / 'index.html', 'text/html; charset=utf-8'); return
            if path == '/api/config':
                try:
                    installed = importlib.util.find_spec('mlx_audio') is not None
                except Exception:
                    installed = False
                self.reply(200, {'token':TOKEN,'python':sys.executable,'mlx_audio':installed,'output':str(OUT),'root':str(ROOT)}); return
            if path == '/api/jobs':
                with LOCK:
                    rows = [public(j) for j in sorted(JOBS.values(), key=lambda j:j['created_at'], reverse=True)]
                self.reply(200, {'jobs':rows}); return
            m = re.fullmatch(r'/api/jobs/([0-9a-f]{32})', path)
            if m:
                with LOCK:
                    job = JOBS.get(m[1]); result = public(job, True) if job else None
                self.reply(200 if result else 404, result or {'error':'任务不存在'}); return
            m = re.fullmatch(r'/api/audio/([0-9a-f]{32})/([^/]+)', path)
            if m:
                name = unquote(m[2]); jid = m[1]
                with LOCK:
                    job = JOBS.get(jid)
                    valid = job and job['status']=='done' and any(f['name']==name for f in job['files'])
                if valid and Path(name).name == name:
                    p = OUT / jid / name
                    if p.is_file() and not p.is_symlink():
                        self.send_file(p, FORMATS[p.suffix.lower()[1:]], True); return
            self.reply(404, {'error':'资源不存在'})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self.reply(500, {'error':str(e)})

    def do_POST(self):
        if not self.allowed(True): return
        if voice_analysis.route_post(self, sys.modules[__name__]): return
        if asr.route_post(self, sys.modules[__name__]): return
        try:
            if self.headers.get_content_type() != 'application/json':
                raise ValueError('仅接受 JSON 请求')
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 256*1024:
                raise ValueError('请求大小不合法')
            data = json.loads(self.rfile.read(size))
            path = urlsplit(self.path).path
            if path == '/api/jobs':
                if importlib.util.find_spec('mlx_audio') is None:
                    raise ValueError('当前 Python 未安装 mlx-audio，请用原有虚拟环境启动 server.py')
                job = make_job(data)
                with LOCK:
                    self.reply(202, public(job))
                return
            m = re.fullmatch(r'/api/jobs/([0-9a-f]{32})/favorite', path)
            if m:
                with LOCK:
                    job = JOBS.get(m[1])
                    if not job:
                        self.reply(404, {'error':'任务不存在'}); return
                    update(job, favorite=flag(data, 'favorite'))
                    self.reply(200, public(job)); return
            self.reply(404, {'error':'接口不存在'})
        except (ValueError, OSError, TypeError) as e:
            self.reply(400, {'error':str(e)})
        except Exception as e:
            self.reply(500, {'error':str(e)})


def main():
    global OUT, PORT, STOPPING
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    opts = parser.parse_args()
    PORT = opts.port; OUT = opts.output_dir.expanduser().resolve(); OUT.mkdir(parents=True, exist_ok=True)
    restore()
    httpd = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    threading.Thread(target=worker, daemon=True).start()
    print(f'Qwen3-TTS Studio: http://127.0.0.1:{PORT}', flush=True)
    print(f'Python: {sys.executable}\n输出目录: {OUT}', flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with LOCK:
            STOPPING = True
            if ACTIVE and ACTIVE.poll() is None:
                try: os.killpg(ACTIVE.pid, signal.SIGTERM)
                except ProcessLookupError: pass
        httpd.server_close()


if __name__ == '__main__':
    main()
