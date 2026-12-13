"""Qwen3-ASR local speech-to-text extension for Qwen3-TTS Studio."""
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

MODELS = {
    '1.7B-bf16': 'mlx-community/Qwen3-ASR-1.7B-bf16',
    '1.7B-8bit': 'mlx-community/Qwen3-ASR-1.7B-8bit',
    '0.6B-8bit': 'mlx-community/Qwen3-ASR-0.6B-8bit',
}
DEFAULT_MODEL = '1.7B-bf16'
LANGUAGES = ['Chinese', 'Cantonese', 'English', 'German', 'Spanish', 'French',
             'Italian', 'Portuguese', 'Russian', 'Korean', 'Japanese']
MAX_BYTES = 100 * 1024 * 1024
MAX_SECONDS = 1800
EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac', '.aiff', '.aif',
              '.opus', '.webm', '.mp4', '.mov', '.mkv', '.m4v'}
JOBS = {}
PRIVATE = {}


def public(job):
    return dict(job)


def cache_root():
    env = os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE')
    if env:
        return Path(env).expanduser()
    home = os.environ.get('HF_HOME')
    if home:
        return Path(home).expanduser() / 'hub'
    return Path.home() / '.cache/huggingface/hub'


def cached(repo):
    folder = cache_root() / ('models--' + repo.replace('/', '--'))
    try:
        return any(p.is_dir() for p in (folder / 'snapshots').iterdir())
    except OSError:
        return False


def build_result(text, segments, duration, model, elapsed, detected=None):
    """Normalize model output; never surface special tokens to the UI."""
    text = re.sub(r'<\|[^|>]*\|>', '', str(text or '')).strip()
    if not text:
        raise ValueError('没有识别到语音内容，请确认音频包含清晰人声')
    clean, languages = [], []

    def add(lang):
        lang = str(lang or '').strip()
        if lang and lang.lower() != 'none' and lang not in languages:
            languages.append(lang)

    if isinstance(detected, str):
        add(detected)
    elif isinstance(detected, (list, tuple)):
        for item in detected:
            add(item)

    def seconds(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return round(number, 3) if number >= 0 else None

    for item in segments or []:
        if not isinstance(item, dict):
            continue
        piece = re.sub(r'<\|[^|>]*\|>', '', str(item.get('text') or '')).strip()
        if not piece:
            continue
        add(item.get('language'))
        clean.append(dict(text=piece, language=str(item.get('language') or '').strip(),
                          start=seconds(item.get('start')), end=seconds(item.get('end'))))

    return dict(text=text, language='、'.join(languages) if languages else '未检测到',
                languages=languages, segments=clean, duration=round(float(duration or 0), 3),
                model=model, elapsed=elapsed)


def route_get(h, core):
    path = urlsplit(h.path).path
    if path == '/api/asr/config':
        h.reply(200, {
            'models': [dict(id=k, name=f'Qwen3-ASR {k}', repo=v, cached=cached(v))
                       for k, v in MODELS.items()],
            'default_model': DEFAULT_MODEL, 'languages': LANGUAGES,
            'offline_forced': os.environ.get('HF_HUB_OFFLINE') == '1',
            'ffmpeg': bool(shutil.which('ffmpeg')), 'max_bytes': MAX_BYTES,
            'max_seconds': MAX_SECONDS,
        })
        return True
    m = re.fullmatch(r'/api/asr/([0-9a-f]{32})', path)
    if m:
        with core.LOCK:
            job = JOBS.get(m[1])
            data = public(job) if job else None
        h.reply(200 if data else 404, data or {'error': '转写任务不存在，服务重启后需重新提交'})
        return True
    return False


def route_post(h, core):
    url = urlsplit(h.path)
    if url.path != '/api/asr':
        return False
    folder = None
    try:
        if h.headers.get_content_type() != 'application/octet-stream':
            raise ValueError('请通过页面上传音频文件')
        size = int(h.headers.get('Content-Length', '0'))
        if not 0 < size <= MAX_BYTES:
            raise ValueError('音频大小须在 1 字节至 100 MB 之间')
        qs = parse_qs(url.query)
        name = qs.get('filename', ['audio.wav'])[0]
        ext = Path(name).suffix.lower()
        if ext not in EXTENSIONS:
            raise ValueError('不支持的音频或视频格式')
        language = qs.get('language', [''])[0]
        if language and language not in LANGUAGES:
            raise ValueError('识别语言不合法')
        model_key = qs.get('model', [DEFAULT_MODEL])[0]
        if model_key not in MODELS:
            raise ValueError('ASR 模型不合法')
        context = qs.get('context', [''])[0]
        if len(context) > 500 or '\0' in context:
            raise ValueError('上下文 / 热词不能超过 500 字')
        offline = qs.get('offline', ['0'])[0] == '1'
        if not shutil.which('ffmpeg'):
            raise ValueError('未找到 ffmpeg，请先 brew install ffmpeg')
        if importlib.util.find_spec('mlx_audio') is None:
            raise ValueError('请使用安装了 mlx-audio 的 Python 环境启动')
        with core.LOCK:
            if sum(j['status'] in ('queued', 'running', 'uploading') for j in JOBS.values()) >= 4:
                raise ValueError('转写任务队列已满，请稍后再试')
            jid = uuid.uuid4().hex
            job = dict(id=jid, name=Path(name).name[:200], status='uploading', stage='接收音频',
                       created_at=core.now(), model=MODELS[model_key], model_key=model_key,
                       language=language or 'Auto', context=context, offline=offline,
                       duration=None, error='', result=None)
            JOBS[jid] = job
        folder = Path(tempfile.mkdtemp(prefix='qwen-asr-'))
        src = folder / ('source' + ext)
        with src.open('wb') as f:
            remaining = size
            while remaining:
                block = h.rfile.read(min(remaining, 65536))
                if not block:
                    raise ValueError('音频上传不完整')
                f.write(block)
                remaining -= len(block)
        with core.LOCK:
            PRIVATE[jid] = (folder, src, offline)
            job.update(status='queued', stage='等待转写队列')
            core.TASKS.put(('asr', jid))
        h.reply(202, public(job))
    except (ValueError, OSError, TypeError) as e:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        if 'jid' in locals():
            with core.LOCK:
                JOBS[jid].update(status='failed', stage='上传失败', error=str(e))
        h.close_connection = True
        h.reply(400, {'error': str(e)})
    return True


def run(core, jid):
    """Runs on the TTS worker, so heavy local models never overlap."""
    job = None
    folder = None
    with core.LOCK:
        job = JOBS[jid]
        folder, src, offline = PRIVATE[jid]
        job.update(status='running', stage='音频预处理', started_at=core.now())
    start = time.monotonic()
    try:
        if core.STOPPING:
            raise RuntimeError('服务已关闭')
        wav = folder / 'decoded.wav'
        output = folder / 'result.json'
        log = folder / 'asr.log'
        # Local files only; decode to the 16 kHz mono PCM the model expects.
        command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                   '-protocol_whitelist', 'file,pipe', '-i', str(src),
                   '-t', str(MAX_SECONDS + 1), '-vn', '-ac', '1', '-ar', '16000',
                   '-c:a', 'pcm_s16le', '-y', str(wav)]
        p = subprocess.run(command, capture_output=True, timeout=300)
        if p.returncode or not wav.is_file():
            raise RuntimeError('音频解码失败：' + p.stderr.decode(errors='replace')[-1200:])
        with wave.open(str(wav), 'rb') as f:
            duration = f.getnframes() / f.getframerate()
        if duration > MAX_SECONDS:
            raise ValueError('音频超过 30 分钟，请分成多段后再转写')
        if duration < 0.3:
            raise ValueError('音频太短，无法转写')
        params = dict(model=job['model'],
                      language=None if job['language'] == 'Auto' else job['language'],
                      context=job['context'], duration=duration)
        (folder / 'params.json').write_text(json.dumps(params, ensure_ascii=False), encoding='utf-8')
        with core.LOCK:
            job.update(stage='加载模型并转写', duration=round(duration, 3))
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        if offline:
            env['HF_HUB_OFFLINE'] = '1'
        with log.open('wb') as f:
            with core.LOCK:
                if core.STOPPING:
                    raise RuntimeError('服务已关闭')
                proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                         '--infer', str(wav), str(output)],
                                        cwd=core.ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                core.ACTIVE = proc
            try:
                rc = proc.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise RuntimeError('转写超时（60 分钟）')
        if rc or not output.is_file():
            with log.open('rb') as f:
                f.seek(max(0, log.stat().st_size - 3500))
                tail = f.read().decode(errors='replace')
            raise RuntimeError(f'转写失败（退出码 {rc}）：\n{tail}')
        result = json.loads(output.read_text(encoding='utf-8'))
        with core.LOCK:
            job.update(status='done', stage='转写完成', result=result)
    except Exception as e:
        if job is not None:
            with core.LOCK:
                job.update(status='failed', stage='转写失败', error=str(e))
    finally:
        with core.LOCK:
            core.ACTIVE = None
            if job is not None:
                job.update(finished_at=core.now(),
                           elapsed=round(time.monotonic() - start, 2))
            PRIVATE.pop(jid, None)
        if folder:
            shutil.rmtree(folder, ignore_errors=True)


def infer(wav, output):
    from mlx_audio.stt import load
    folder = Path(output).parent
    params = json.loads((folder / 'params.json').read_text(encoding='utf-8'))
    model = load(params['model'])
    start = time.monotonic()
    result = model.generate(wav, language=params.get('language') or None,
                            system_prompt=params.get('context') or None,
                            chunk_duration=300)
    payload = build_result(getattr(result, 'text', ''),
                           getattr(result, 'segments', None),
                           params['duration'], params['model'],
                           round(time.monotonic() - start, 2),
                           getattr(result, 'language', None))
    Path(output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--infer':
        raise SystemExit('Usage: asr.py --infer input.wav result.json')
    infer(sys.argv[2], sys.argv[3])
