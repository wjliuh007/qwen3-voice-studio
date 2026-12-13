"""Qwen3-TTS Studio V4: local forced alignment and subtitle exports."""
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unicodedata
import wave
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

MODEL_PREFIX = 'mlx-community/Qwen3-ForcedAligner-0.6B-'
FORMATS = {'json':'application/json', 'srt':'application/x-subrip', 'ass':'text/plain', 'vtt':'text/vtt', 'txt':'text/plain', 'lrc':'text/plain', 'csv':'text/csv'}
LANGS = {'Chinese','English','Japanese','Korean','German','French','Russian','Portuguese','Spanish','Italian'}
MAX_SECONDS = 300


def options(data, job):
    opt = data.get('subtitles', {})
    if not isinstance(opt, dict): raise ValueError('字幕配置必须为对象')
    formats = opt.get('formats', [])
    if not isinstance(formats, list) or any(not isinstance(x,str) or x not in FORMATS for x in formats):
        raise ValueError('字幕格式不合法')
    formats = list(dict.fromkeys(formats))
    if not formats: return
    precision = opt.get('precision', 'bf16')
    if precision not in ('bf16','8bit'): raise ValueError('对齐模型精度不合法')
    max_chars = opt.get('max_chars', 18)
    if type(max_chars) is not int or not 8 <= max_chars <= 64: raise ValueError('字幕每行长度须为 8–64')
    punct = opt.get('punctuation', True)
    if type(punct) is not bool: raise ValueError('标点分句参数不合法')
    language = opt.get('language') or job['language']
    if language not in LANGS: raise ValueError('开启字幕时请选择明确的对齐语言，不支持 Auto 自动推断')
    spoken = opt.get('spoken_text','')
    if not isinstance(spoken,str) or len(spoken)>16000 or '\0' in spoken: raise ValueError('实际朗读文本不合法')
    if not job['join']: raise ValueError('字幕对齐需要开启合并音频片段')
    job['subtitles'] = dict(formats=formats,precision=precision,max_chars=max_chars,punctuation=punct,language=language,spoken_text=spoken.strip())
    job['alignment'] = dict(status='queued', stage='等待语音合成', files=[], error='', warnings=[])


def significant(c):
    return unicodedata.category(c)[0] in 'LN' or unicodedata.category(c) in ('Mn','Mc')


def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if significant(c))


def items_to_timeline(result, text, original, audio_name, duration, config):
    """Preserve native tokens; never distribute a word timestamp into fake characters."""
    units=[]; warnings=[]; previous=0
    for item in result:
        get = item.get if isinstance(item,dict) else lambda k: getattr(item,k)
        token=str(get('text')); start=float(get('start_time')); end=float(get('end_time'))
        if not token.strip() or not norm(token): continue
        if not math.isfinite(start) or not math.isfinite(end): raise ValueError('模型返回非有限时间戳')
        a,b=round(start*1000),round(end*1000)
        if a<0 or b<a or a<previous or b>duration+100:
            raise ValueError(f'时间戳越界或非单调：{token} ({a}, {b})')
        a=min(a,duration); b=min(b,duration)
        units.append(dict(index=len(units),text=token,start=a,end=b,duration=b-a)); previous=b
    if not units: raise ValueError('未获得有效对齐结果')
    if any(u['duration']==0 for u in units): warnings.append('存在零时长对齐单元，保留模型原始时间，不人工编造时长。')
    # Map punctuation and whitespace back onto tokens by matching normalized original text.
    # Original text spans are Unicode code point indexes, not UTF-16 indexes.
    positions=[]; flat=''
    for i,c in enumerate(text):
        n=norm(c); flat+=n; positions.extend([i]*len(n))
    token_flat=''.join(norm(u['text']) for u in units)
    if flat!=token_flat:
        raise ValueError('对齐返回文字与实际朗读文本不一致；请填写准确的朗读文本（数字、日期、缩写请写成实际读音）')
    cursor=0; starts=[]
    for u in units:
        starts.append(positions[cursor]); cursor+=len(norm(u['text']))
    if len(set(starts))!=len(starts): raise ValueError('无法无歧义映射文字，请改用普通全角/半角文本')
    for i,u in enumerate(units):
        a=0 if i==0 else starts[i]; b=starts[i+1] if i+1<len(starts) else len(text)
        u.update(display_text=text[a:b],text_start=a,text_end=b)
    # Chinese native units typically characters; English words and mixed content may be grouped.
    granularity='character' if all(len(norm(u['text']))==1 for u in units) else 'mixed_or_word'
    if granularity!='character' and config['language']=='Chinese': warnings.append('部分单元为词或连续字符；保留模型返回粒度，不伪造逐字时间。')
    if re.search(r'[0-9A-Za-z]',text) and config['language']=='Chinese': warnings.append('中文数字、英文缩写的实际读音可能不同，请试听核对，必要时使用实际朗读文本。')
    if text!=original: warnings.append('字幕按实际朗读文本导出；原始合成文案另存于 JSON/TXT。')
    cues=[]; group=[]; count=0
    def flush():
        nonlocal group,count
        if not group:return
        a=group[0]['start']; b=group[-1]['end']; rendered=re.sub(r'[\r\n]+',' ',''.join(x['display_text'] for x in group)).strip()
        # Zero duration cues cannot be represented faithfully in subtitle files; retain in JSON.
        if b>a and rendered: cues.append(dict(index=len(cues)+1,start=a,end=b,text=rendered,unit_start=group[0]['index'],unit_end=group[-1]['index']+1))
        group=[];count=0
    for u in units:
        n=len(u['display_text'].strip())
        if group and (count+n>config['max_chars'] or u['start']-group[-1]['end']>=700): flush()
        group.append(u);count+=n
        if config['punctuation'] and re.search(r'[。！？；，、!?;,.…\n]',u['display_text']): flush()
    flush()
    if not cues: warnings.append('没有正时长的字幕段，请检查原音频和模型返回结果。')
    return dict(version='1.0',schema='qwen-studio-timeline',audio=audio_name,language=config['language'],model=MODEL_PREFIX+config['precision'],time_unit='ms',duration=duration,timestamp_resolution_ms=80,granularity=granularity,text=original,alignment_text=text,characters=units,cues=cues,warnings=warnings)


def stamp(ms, sep=','):
    s,m=divmod(ms,1000); h,s=divmod(s,3600); mi,s=divmod(s,60)
    return f'{h:02}:{mi:02}:{s:02}{sep}{m:03}'


def ass_time(cs):
    s,c=divmod(cs,100);h,s=divmod(s,3600);m,s=divmod(s,60)
    return f'{h}:{m:02}:{s:02}.{c:02}'


def ass_text(s):
    # Avoid ASS override injection from user-supplied text.
    return s.replace('\\','＼').replace('{','｛').replace('}','｝').replace('\r','').replace('\n',r'\N')


ASS_HEADER='''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,PingFang SC,64,&H0000D7FF,&H00FFFFFF,&H00111111,&H80000000,0,0,0,0,100,100,0,0,1,3,0,2,72,72,90,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''


def export_all(folder, timeline, formats):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    stem=Path(timeline['audio']).stem; units=timeline['characters']; cues=timeline['cues']; names=[]
    # Internal canonical file for preview even if user does not request JSON export.
    (folder/'timeline.internal.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf-8')
    for fmt in formats:
        p=folder/(stem+'.'+fmt)
        if fmt=='json': body=json.dumps(timeline,ensure_ascii=False,indent=2)+'\n'
        elif fmt=='txt': body=timeline['text']+'\n'
        elif fmt=='csv':
            with p.open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f);writer.writerow(['index','text','start_ms','end_ms','duration_ms','display_text'])
                for u in units:
                    # Protect spreadsheet readers against formula injection.
                    def safe(v):return "'"+v if v.startswith(('=','+','-','@','\t','\r')) else v
                    writer.writerow([u['index'],safe(u['text']),u['start'],u['end'],u['duration'],safe(u['display_text'])])
            names.append(p.name);continue
        elif fmt=='srt':body=''.join(f"{c['index']}\n{stamp(c['start'])} --> {stamp(c['end'])}\n{c['text']}\n\n" for c in cues)
        elif fmt=='vtt':
            import html
            body='WEBVTT\n\n'
            for c in cues:
                parts=[]; last=c['start']
                for u in units[c['unit_start']:c['unit_end']]:
                    if last<u['start']<c['end']:
                        parts.append('<'+stamp(u['start'],'.')+'>');last=u['start']
                    parts.append(html.escape(re.sub(r'[\r\n]+',' ',u['display_text']),quote=False))
                body+=f"{stamp(c['start'],'.')} --> {stamp(c['end'],'.')}\n{''.join(parts).strip()}\n\n"
        elif fmt=='lrc':
            def lrc(ms):
                m,r=divmod(ms,60000);s,c=divmod(r//10,100);return f'{m:02}:{s:02}.{c:02}'
            body='[ti:'+stem.replace('\n',' ')+']\n'+''.join('['+lrc(c['start'])+']'+''.join('<'+lrc(u['start'])+'>'+u['display_text'].replace('\n',' ') for u in units[c['unit_start']:c['unit_end']]).strip()+'\n' for c in cues)
        elif fmt=='ass':
            body=ASS_HEADER
            for c in cues:
                # \k uses centiseconds. Include gaps with non-visible hard spaces,
                # and round absolute boundaries to avoid cumulative drift.
                start=round(c['start']/10); end=round(c['end']/10)
                if end<=start:continue
                pos=start;parts=[]
                for u in units[c['unit_start']:c['unit_end']]:
                    a=max(pos,round(u['start']/10));b=max(a,round(u['end']/10))
                    if a>pos:parts.append(r'{\k'+str(a-pos)+r'\alpha&HFF&}\h{\alpha&H00&}')
                    parts.append(r'{\k'+str(b-a)+'}'+ass_text(u['display_text']));pos=b
                body+=f'Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{"".join(parts)}\n'
        p.write_text(body,encoding='utf-8');names.append(p.name)
    return names


def infer(directory, audio):
    directory=Path(directory); audio=Path(audio);job=json.loads((directory/'metadata.json').read_text(encoding='utf-8')); config=job['subtitles']
    text=config['spoken_text'] or job['text']
    if not norm(text):raise ValueError('朗读文本无可对齐字符')
    with tempfile.TemporaryDirectory(prefix='qwen-align-') as temp:
        wav=Path(temp)/'align.wav'
        # Decode final file as mono 16k PCM; reject rather than silently truncating beyond model limit.
        cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-protocol_whitelist','file,pipe','-i',str(audio),'-t',str(MAX_SECONDS+1),'-vn','-ac','1','-ar','16000','-c:a','pcm_s16le','-y',str(wav)]
        p=subprocess.run(cmd,capture_output=True,timeout=180)
        if p.returncode:raise RuntimeError('FFmpeg 解码失败：'+p.stderr.decode(errors='replace')[-1200:])
        with wave.open(str(wav),'rb') as f: duration=round(f.getnframes()*1000/f.getframerate())
        if not 0<duration<=MAX_SECONDS*1000:raise ValueError('音频超过 5 分钟或为空；请分段合成并对齐')
        from mlx_audio.stt import load
        model=load(MODEL_PREFIX+config['precision'])
        result=model.generate(str(wav),text=text,language=config['language'])
        timeline=items_to_timeline(result,text,job['text'],audio.name,duration,config)
        names=export_all(directory/'subtitles',timeline,config['formats'])
        (directory/'subtitles'/'manifest.json').write_text(json.dumps({'names':names,'warnings':timeline['warnings'],'unit_count':len(timeline['characters']),'cue_count':len(timeline['cues'])},ensure_ascii=False),encoding='utf-8')


def after_tts(core,job,files):
    if not job.get('subtitles'):return
    directory=core.OUT/job['id']; folder=directory/'subtitles'
    try:
        if len(files)!=1:raise ValueError('生成结果不是单一音频；请开启合并音频片段后重试')
        if not shutil.which('ffmpeg'):raise RuntimeError('未安装 ffmpeg，请执行 brew install ffmpeg')
        core.update(job,alignment=dict(status='running',stage='逐字对齐及字幕导出',files=[],error='',warnings=[]))
        audio=directory/files[0]['name']
        with (directory/'alignment.log').open('wb') as log:
            with core.LOCK:
                if core.STOPPING:raise RuntimeError('服务已关闭')
                proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--infer',str(directory),str(audio)],cwd=core.ROOT,env={**os.environ,**job['env'],'PYTHONUNBUFFERED':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                core.ACTIVE=proc
            try:rc=proc.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('字幕对齐超时（30分钟）')
        if rc:raise RuntimeError('字幕对齐失败（退出码 '+str(rc)+'）：'+(directory/'alignment.log').read_text(errors='replace')[-3500:])
        manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        exports=[dict(name=n,size=(folder/n).stat().st_size,url=f"/api/subtitles/{job['id']}/{quote(n)}") for n in manifest['names']]
        core.update(job,alignment=dict(status='done',stage='字幕已生成',files=exports,error='',warnings=manifest['warnings'],unit_count=manifest['unit_count'],cue_count=manifest['cue_count'],timeline_url=f"/api/subtitles/{job['id']}/timeline"))
    except Exception as e:
        core.update(job,alignment=dict(status='failed',stage='音频已生成，字幕失败',files=[],error=str(e),warnings=[]))
    finally:
        with core.LOCK:core.ACTIVE=None


def route_get(h,core):
    path=urlsplit(h.path).path
    m=re.fullmatch(r'/api/subtitles/([a-f0-9]{32})/([^/]+)',path)
    if not m:return False
    jid,name=m[1],unquote(m[2]);folder=core.OUT/jid/'subtitles'
    with core.LOCK:
        job=core.JOBS.get(jid); a=(job or {}).get('alignment',{}); valid=a.get('status')=='done' and (name=='timeline' or any(f['name']==name for f in a.get('files',[])))
    if valid and Path(name).name==name:
        p=folder/('timeline.internal.json' if name=='timeline' else name)
        if p.is_file() and not p.is_symlink():
            fmt='json' if name=='timeline' else p.suffix[1:]
            if fmt in FORMATS:
                h.send_file(p,FORMATS[fmt]+'; charset=utf-8');return True
    h.reply(404,{'error':'字幕文件不存在'});return True


if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1]!='--infer':raise SystemExit('Usage: subtitle_alignment.py --infer JOB_DIR AUDIO')
    infer(sys.argv[2],sys.argv[3])
