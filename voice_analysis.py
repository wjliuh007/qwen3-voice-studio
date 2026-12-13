"""Local voice analysis extension for Qwen3-TTS Studio v2 (stdlib server)."""
import ast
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
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

MODEL = 'mlx-community/Qwen2-Audio-7B-Instruct-4bit'
MAX_BYTES = 50 * 1024 * 1024
EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac', '.aiff', '.aif', '.opus', '.webm', '.mp4'}
FIELDS = {'gender':'性别听感','age':'年龄听感','pitch':'音高','brightness':'明亮度','thickness':'厚度','texture':'颗粒感','breathiness':'气声','resonance':'共鸣听感','speed':'语速','rhythm':'节奏','articulation':'咬字','intonation':'语调','emotion':'情绪','style':'表达风格'}
PROMPT = '''请听这段音频，只分析说话者的通用声音和表达风格，不要转录原文，不识别身份，不模仿特定真实人物。只输出一个合法 JSON 对象，值使用简体中文短语或句子。无法判断的值填“不确定”。字段：gender（性别听感）、age（年龄听感）、pitch（音高听感）、brightness（明亮度）、thickness（厚度）、texture（颗粒感）、breathiness（气声）、resonance（共鸣听感）、speed（语速）、rhythm（节奏）、articulation（咬字）、intonation（语调）、emotion（情绪）、style（表达风格）、summary（自然语言概括）、design_prompt（用于设计原创音色的中文描述）。design_prompt 仅保留广泛通用的声音风格，主动改变至少两项个体化听觉特征，例如音高与颗粒感；不要包含人物姓名、原文内容、身份推测或追求与原声音一致的要求。不要编造精确声学测量数值。'''
JOBS = {}
PRIVATE = {}


def clean(v):
    if isinstance(v, str):
        return v.strip()[:3500]
    if isinstance(v, list):
        return '、'.join(str(x) for x in v)[:3500]
    return ''


def parse_result(raw):
    raw = str(raw).strip()[:20000]
    obj = None
    decoder = json.JSONDecoder()
    for m in re.finditer(r'\{', raw):
        try:
            val, _ = decoder.raw_decode(raw[m.start():])
            if isinstance(val, dict) and any(k in val for k in (*FIELDS, 'summary', 'design_prompt')):
                obj = val
                break
        except ValueError:
            pass
    if obj is None:
        # Qwen2-Audio sometimes emits a Python dict (single quotes), even
        # when asked for JSON. Parse literals safely; never execute model text.
        end = raw.rfind('}') + 1
        for m in re.finditer(r'\{', raw):
            try:
                val = ast.literal_eval(raw[m.start():end])
            except (ValueError, SyntaxError, TypeError, RecursionError):
                continue
            if isinstance(val, dict) and any(k in val for k in (*FIELDS, 'summary', 'design_prompt')):
                obj = val
                break
    if not raw:
        raise ValueError('模型返回空结果，请更换人声样本后重试')
    obj = obj or {}
    profile = {k: clean(obj.get(k)) or '不确定' for k in FIELDS}
    summary = clean(obj.get('summary')) or raw
    # Never silently treat a free-text analysis as an original-design instruction.
    draft = clean(obj.get('design_prompt'))
    if not draft:
        parts = [f'{FIELDS[k]}：{profile[k]}' for k in ('speed','rhythm','articulation','emotion','style') if profile[k] != '不确定']
        draft = '设计一个具有独立辨识度的原创声音，不模仿任何真实人物。' + ('表达风格参考：'+'；'.join(parts)+'。' if parts else '') + '采用自然中等音高、清晰柔和的声音质感和自然语调；请根据实际需求继续调整。'
    return dict(profile=profile, summary=summary, design_prompt=draft, raw=raw, structured=bool(obj))


def public(job):
    return dict(job)


def route_get(h, core):
    path = urlsplit(h.path).path
    if path == '/api/voice-analysis/config':
        h.reply(200, {'model':MODEL,'ffmpeg':bool(shutil.which('ffmpeg')),'max_bytes':MAX_BYTES,'max_seconds':30}); return True
    m = re.fullmatch(r'/api/voice-analysis/([0-9a-f]{32})', path)
    if m:
        with core.LOCK:
            job = JOBS.get(m[1]); data = public(job) if job else None
        h.reply(200 if data else 404, data or {'error':'分析任务不存在，服务重启后需重新提交'}); return True
    return False


def route_post(h, core):
    url = urlsplit(h.path)
    if url.path != '/api/voice-analysis': return False
    folder = None
    try:
        if h.headers.get_content_type() != 'application/octet-stream':
            raise ValueError('请通过页面上传音频文件')
        size = int(h.headers.get('Content-Length','0'))
        if not 0 < size <= MAX_BYTES: raise ValueError('音频大小须在 1 字节至 50 MB 之间')
        qs = parse_qs(url.query)
        name = qs.get('filename',['reference.wav'])[0]
        ext = Path(name).suffix.lower()
        if ext not in EXTENSIONS: raise ValueError('不支持的音频格式')
        offset = float(qs.get('offset',['0'])[0])
        if not 0 <= offset <= 86400: raise ValueError('起始秒数不合法')
        if not shutil.which('ffmpeg'): raise ValueError('未找到 ffmpeg，请先 brew install ffmpeg')
        if importlib.util.find_spec('mlx_audio') is None: raise ValueError('请使用安装了 mlx-audio 的 Python 环境启动')
        with core.LOCK:
            if sum(j['status'] in ('queued','running','uploading') for j in JOBS.values()) >= 4:
                raise ValueError('分析任务队列已满，请稍后再试')
            jid = uuid.uuid4().hex
            job = dict(id=jid, name=Path(name).name[:200], status='uploading', stage='接收音频', created_at=core.now(), model=MODEL, offset=offset, error='', result=None)
            JOBS[jid] = job
        folder = Path(tempfile.mkdtemp(prefix='qwen-voice-analysis-'))
        src = folder / ('source'+ext)
        with src.open('wb') as f:
            remaining = size
            while remaining:
                b = h.rfile.read(min(remaining, 65536))
                if not b: raise ValueError('音频上传不完整')
                f.write(b); remaining -= len(b)
        with core.LOCK:
            PRIVATE[jid] = (folder, src, qs.get('offline',['0'])[0]=='1')
            job.update(status='queued', stage='等待推理队列')
            core.TASKS.put(('voice_analysis', jid))
        h.reply(202, public(job))
    except (ValueError, OSError, TypeError) as e:
        if folder: shutil.rmtree(folder, ignore_errors=True)
        if 'jid' in locals():
            with core.LOCK: JOBS[jid].update(status='failed', error=str(e), stage='上传失败')
        h.close_connection = True
        h.reply(400, {'error':str(e)})
    return True


def run(core, jid):
    """Runs on the original TTS worker, so GPU-heavy tasks never overlap."""
    with core.LOCK:
        job = JOBS[jid]; folder, src, offline = PRIVATE[jid]
        job.update(status='running', stage='音频预处理', started_at=core.now())
    start = time.monotonic()
    try:
        if core.STOPPING: raise RuntimeError('服务已关闭')
        wav = folder / 'reference.wav'; output = folder / 'result.json'; log = folder / 'analysis.log'
        # Explicitly restrict local input protocols and duration; no original audio is retained.
        command = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-protocol_whitelist','file,pipe','-ss',str(job['offset']),'-i',str(src),'-t','30','-vn','-ac','1','-ar','16000','-c:a','pcm_s16le','-y',str(wav)]
        p = subprocess.run(command, capture_output=True, timeout=60)
        if p.returncode or not wav.is_file() or wav.stat().st_size < 32044:
            raise RuntimeError('音频预处理失败，或选中片段不足约1秒：'+p.stderr.decode(errors='replace')[-1200:])
        with core.LOCK: job.update(stage='加载模型并分析声音')
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        if offline: env['HF_HUB_OFFLINE']='1'
        with log.open('wb') as f:
            with core.LOCK:
                if core.STOPPING: raise RuntimeError('服务已关闭')
                proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--infer',str(wav),str(output)], cwd=core.ROOT, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                core.ACTIVE = proc
            try: rc = proc.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait(); raise RuntimeError('音色分析超时（30分钟）')
        if rc or not output.is_file():
            with log.open('rb') as f:
                f.seek(max(0,log.stat().st_size-3500)); tail=f.read().decode(errors='replace')
            raise RuntimeError(f'模型分析失败（退出码 {rc}）：\n{tail}')
        result = json.loads(output.read_text(encoding='utf-8'))
        with core.LOCK: job.update(status='done',stage='分析完成',result=result)
    except Exception as e:
        with core.LOCK: job.update(status='failed',stage='分析失败',error=str(e))
    finally:
        with core.LOCK:
            core.ACTIVE = None; job.update(finished_at=core.now(),elapsed=round(time.monotonic()-start,2)); PRIVATE.pop(jid,None)
        shutil.rmtree(folder, ignore_errors=True)


def infer(wav, output):
    from mlx_audio.stt.utils import load_model
    model = load_model(MODEL)
    result = model.generate(wav, prompt=PROMPT, max_tokens=1400)
    raw = getattr(result,'text',None)
    if not isinstance(raw,str): raise RuntimeError('模型未返回文本，请检查 MLX-Audio 版本')
    Path(output).write_text(json.dumps(parse_result(raw),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--infer': raise SystemExit('Usage: voice_analysis.py --infer input.wav result.json')
    infer(sys.argv[2],sys.argv[3])
