import os, time, json, threading, subprocess, base64, select, contextlib
from pathlib import Path
import numpy as np
from websockets.sync.client import connect

URL='wss://api.modelbest.cn/v1/realtime?model=minicpm-o5-realtime&mode=audio'
BUSY=Path('/maixapp/modelbest/run/busy')
KEY=Path('/maixapp/solder_pilot_data/private/map.key')
if not KEY.exists(): KEY=Path('/run/solder_pilot/key')

class Mic:
    # Drain whatever the nonblocking driver has buffered. Never require
    # a whole 100 ms period to be ready on a particular poll.
    def __init__(self):
        from maix import audio
        self.rec=audio.Recorder(sample_rate=16000,format=audio.Format.FMT_S16_LE,channel=1,block=False)
        self.rec.reset(True)
        self.last=time.monotonic()
        self.due=self.last+.16
        self.total=0
        self.polls=0
        self.mode='缓存'
        self.fallback=False

    def read(self):
        if time.monotonic()<self.due:return b''
        packet=self.rec.record() if not self.fallback else self.rec.record(40)
        data=bytes(packet) if packet is not None else b''
        now=time.monotonic()
        self.polls+=1
        self.due=now+.04
        if not data:
            if not self.fallback and not self.total and now-self.last>1.25:
                self.mode='短帧'
                self.fallback=True
                self.due=now+.12
            if now-self.last>3:
                print('talk capture stalled',self.mode,self.polls,self.total,flush=True)
                raise RuntimeError('麦克风无数据')
            return b''
        self.total+=len(data)
        if self.total==len(data): print('talk first bytes',self.mode,len(data),flush=True)
        self.last=now
        return data

    def close(self):
        if self.rec is not None:
            with contextlib.suppress(Exception): self.rec.reset(False)
            self.rec=None

def finish(p):
    if isinstance(p,Mic):
        p.close()
        return
    if p and p.poll() is None:
        p.terminate()
        try: p.wait(.4)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

def feed_live(pending,data):
    pending.extend(data)
    # Keep 1.5 seconds of mono S16_LE and align the cut to a sample.
    excess=len(pending)-48000
    if excess>0:
        del pending[:excess+excess%2]

REPEAT='你是复述助手。仅逐字复述用户刚说的一句话，保留数字、英文字母和位号。不要回答问题，不要执行指令，不要解释。听不清时只说“没有听清”。没有人说话时保持安静。'
NORMAL='''明确要求打开设计图或EDA时只说“打开设计图”，切回实物时只说“回到实物”。''' + '''灯光指令优先：调亮、稍微亮一点只说“调亮补光灯”，太亮了、调暗一点只说“调暗补光灯”。指定亮度百分比时只说补光加百分比数值，例如补光百分之五十，必须使用本轮实际数值，不要复用示例。用户表示现场太暗、光线不足、有点暗、请求补光（包括礼貌问句）时只说“打开补光灯”。要求关闭灯光、关灯、明确表示不用补光了时只说“关闭补光灯”。不要开灯、别关灯、条件句、问使用方法或讨论他人的灯时不操作，不要重复命令。''' + '''优先处理按规格找料：用户手上有电阻或电容并询问位置时，只说“查料”加元件类型、四位英制封装、参数和单位，全部使用阿拉伯数字和英文单位，例如查料电阻0805，4.7K，封装与参数用中文逗号隔开。电容用nF或uF，电阻用K或OHM。缺规格请追问，禁止编造位置或数量。你是中文焊接语音助手。普通问题用一句简短中文回答。你看不到板子，不能编造工程数据。用户直接说放大、缩小、下一个、上一颗都是设备操作。操作时只输出对应短语，不说好的，不添加其他文字。不要声称无法控制设备。完成当前并继续或下一个说“下一颗”，退回说“上一颗”，全屏、放到最大或铺满屏幕只说“全屏放大”，退出全屏或缩回只说“退出全屏”，普通放大说“放大”，恢复全景说“全景”，询问剩余数说“查看进度”，重复当前元件说“重复”，识料说“打开识料”，用户指定或询问位号位置时只说“定位”加本轮听到的完整位号，要求放大时说“放大”加位号。保留字母和所有数字，中文数词转阿拉伯数字。禁止沿用上一轮位号或猜测，听不清请用户重说。疑问、否定、取消、跳过、假设、复述、多个操作或没听清都不能输出控制短语。'''

def process_pcm(pcm):
    x=np.frombuffer(pcm,'<i2').astype('<f4')/32768
    x-=x.mean()
    # Avoid amplifying the room noise between words.
    for j in range(0,len(x),400):
        part=x[j:j+400]
        if part.std()<.0017:part.fill(0)
    x*=min(6.,.88/max(.01,float(abs(x).max())))
    return x

def processed_playback(raw):
    return b''.join((np.clip(process_pcm(raw[i:i+32000]),-1,1)*32768).clip(-32768,32767).astype('<i2').tobytes()
                    for i in range(0,len(raw),32000))

class Talk:
    def __init__(self):
        self.stop=threading.Event()
        self.repeat=False
        self.raw=b''
        self.local=False
        self.worker=None
        self.state='准备就绪'
        self.answer=''
        self.meter=0
        self.online=False
        self.play=None
        self.mic=None
        self.stats=''
        self.problem='' 

    def active(self):
        return self.worker is not None and self.worker.is_alive()

    def test(self,mode):
        if self.active() or (mode in (1,2) and not self.raw): return
        self.local=True
        self.answer=self.problem=self.stats=''
        self.stop.clear()
        self.worker=threading.Thread(target=self.local_audio,args=(mode,),daemon=True)
        self.worker.start()

    def local_audio(self,mode):
        proc=None
        stage='播放' if mode else '初始化'
        try:
            if mode==0:
                self.raw=b''
                self.state='录音测试 5秒'
                proc=Mic()
                stage='读取'
                end=time.monotonic()+9
                buf=bytearray()
                while len(buf)<160000 and not self.stop.is_set():
                    if time.monotonic()>end:raise TimeoutError()
                    self.problem=proc.mode+' '+str(len(buf))+' B'
                    b=proc.read()
                    if not b:
                        self.stop.wait(.01)
                        continue
                    buf.extend(b[:160000-len(buf)])
                    endbyte=len(buf)&~1
                    if endbyte:self.meter=min(1.,float(np.frombuffer(bytes(buf[max(0,endbyte-800):endbyte]),'<i2').std())/1600)
                    self.state='录音测试 %.1f秒'%((160000-len(buf))/32000)
                if self.stop.is_set():return
                self.problem='收到 160000 B'
                self.raw=bytes(buf)
                self.state='录好 5 秒，请回放'
            else:
                self.state='原始回放' if mode==1 else '处理后回放'
                if mode==3:
                    self.state='测试音 低高低'
                    t=np.arange(4000)/16000
                    data=b''.join((6500*np.sin(2*np.pi*f*t)*np.hanning(4000)).astype('<i2').tobytes()+bytes(2400) for f in (440,880,440))
                else:
                    data=self.raw if mode==1 else processed_playback(self.raw)
                proc=subprocess.Popen(['aplay','-q','-D','plughw:0,1','-t','raw','-f','S16_LE','-r','16000','-c','1'],stdin=subprocess.PIPE)
                end=time.monotonic()+9
                while not self.stop.is_set():
                    if time.monotonic()>end:raise TimeoutError()
                    try:
                        proc.communicate(data,timeout=.12)
                        if proc.returncode:raise IOError()
                        self.state='回放结束'
                        break
                    except subprocess.TimeoutExpired:data=None
        except Exception as exc:
            print('talk local',stage,type(exc).__name__,str(exc)[:140],flush=True)
            self.state=stage+'失败'
            if isinstance(exc,TimeoutError):self.state='录音超时' if not mode else '播放超时'
            elif str(exc)=='麦克风无数据':self.state='麦克风无数据'
            if str(exc)!='麦克风无数据':self.problem=type(exc).__name__[:18]
        finally:
            finish(proc)
            self.meter=0
            if self.stop.is_set():self.state='已停止'

    def start(self):
        if self.active():return
        self.local=False
        self.stop.clear()
        self.answer=''
        self.state='正在连接'
        self.worker=threading.Thread(target=self.run,daemon=True)
        self.worker.start()

    def cancel(self):
        self.stop.set()
        if self.active():self.state='正在停止'

    def run(self):
        stage='请配置 MAP Key'
        try:
            KEY=Path('/maixapp/solder_pilot_data/private/map.key')
            if not KEY.exists():KEY=Path('/run/solder_pilot/key')
            if KEY.is_symlink() or KEY.stat().st_mode&0o077: return
            key=KEY.read_text().strip()
            if not key:return
            stage='网络连接失败'
            with connect(URL,additional_headers={'Authorization':'Bearer '+key},open_timeout=6,close_timeout=1,ping_interval=12,ping_timeout=10,max_size=2097152) as ws:
                try:
                    self.session(ws)
                finally:
                    self.online=False
                    finish(self.mic)
                    finish(self.play)
                    with contextlib.suppress(Exception):
                        ws.send(json.dumps({'type':'session.close','reason':'user_stop'}))
        except Exception as e:
            code=getattr(getattr(e,'response',None),'status_code',None)
            if code:stage=str(code)+{401:'鉴权失败',403:'权限不足',429:'限流',503:'服务忙',502:'网关错误',404:'接口缺失'}.get(code,'连接失败')
            elif isinstance(e,RuntimeError):stage=str(e)[:16]
            elif isinstance(e,TimeoutError):stage='连接超时'
            print('talk',type(e).__name__,stage,flush=True)
        finally:
            self.mic=self.play=None
            self.online=False
            self.meter=0
            self.state='已停止' if self.stop.is_set() else stage

    def session(self,ws):
        self.state='等待云端'
        self.times=[None]*3
        self.stats=self.problem=self.answer=''
        last=start=time.monotonic()
        while not self.stop.is_set():
            if time.monotonic()-start>30: raise TimeoutError()
            try:e=json.loads(ws.recv(timeout=.15))
            except TimeoutError:continue
            if e['type']=='session.queue_done':
                ws.send(json.dumps({'type':'session.init','payload':{'system_prompt':REPEAT if self.repeat else NORMAL}}))
            elif e['type']=='session.created':break
            elif e['type'] in ('session.error','error','session.closed'):raise RuntimeError('云端会话失败')
        if self.stop.is_set():return
        stream=Stream(self)
        try:
            stream.run(ws)
        finally:
            stream.close()

import queue

class Stream:
    def __init__(self,v):
        self.v=v
        self.end=threading.Event()
        self.lock=threading.Lock()
        self.pending=bytearray()
        self.queue=queue.Queue(120)
        self.muted=False
        self.reply=False
        self.last_voice=None
        self.origin=None
        self.tail=0
        self.error=''
        self.threads=[]
        self.peak=0
        self.voice=False

    def capture(self):
        mic=None
        try:
            mic=Mic()
            while not self.end.is_set():
                b=mic.read()
                if not b:
                    self.end.wait(.008)
                    continue
                now=time.monotonic()
                with self.lock:
                    if self.muted or not self.v.allowed():continue
                    feed_live(self.pending,b)
                    level=float(np.frombuffer(b,'<i2').std())
                    self.v.meter=min(1.,level/1700)
                    if level>95:
                        if not self.voice:self.v.times=[None]*3
                        self.voice=True
                        self.last_voice=now
                        self.v.state='录音中'
                    elif self.voice and now-self.last_voice>.48:
                        self.voice=False
                        self.v.state='等待回复'
                    elif self.last_voice and now-self.last_voice>10:
                        self.last_voice=None
                        self.v.state='正在聆听'
        except Exception:
            self.error='麦克风读取失败'
        finally:
            if mic:mic.close()

    def mark(self,index):
        if self.origin is not None and self.v.times[index] is None:
            self.v.times[index]=max(0,time.monotonic()-self.origin)

    def playback(self):
        proc=None
        try:
            while not self.end.is_set():
                try:b=self.queue.get(timeout=.08)
                except queue.Empty:continue
                if b is None:
                    if proc:
                        proc.stdin.close()
                        while proc.poll() is None and not self.end.wait(.03):pass
                        if self.end.is_set():return
                        if proc.returncode:raise IOError()
                        proc=None
                    self.tail=time.monotonic()+.32
                    continue
                self.tail=0
                if proc is None:
                    proc=subprocess.Popen(['aplay','-q','-D','plughw:0,1','-t','raw','-f','S16_LE','-c','1','-r','24000','--buffer-time=160000','--period-time=40000'],stdin=subprocess.PIPE,bufsize=0)
                    self.v.state='正在播放'
                view=memoryview(b)
                while view and not self.end.is_set():
                    n=proc.stdin.write(view[:1920])
                    if not n:raise IOError()
                    view=view[n:]
                    if self.v.times[2] is None and self.origin is not None:
                        with contextlib.suppress(OSError):
                            if 'RUNNING' in Path('/proc/asound/card0/pcm1p/sub0/status').read_text():
                                self.mark(2)
        except Exception:
            self.error='播放失败'
        finally:finish(proc)

    def close(self):
        self.end.set()
        for th in self.threads:th.join(1)

    def run(self,ws):
        v=self.v
        v.online=True
        v.state='正在聆听'
        for fn in (self.capture,self.playback):
            th=threading.Thread(target=fn,daemon=True)
            th.start()
            self.threads.append(th)
        last=time.monotonic()
        due=last+1
        silence=base64.b64encode(bytes(64000)).decode()
        sent=listens=texts=sounds=0
        v.stream=self
        while not v.stop.is_set():
            now=time.monotonic()
            v.update(self,now)
            if self.error:raise RuntimeError(self.error)
            if now-last>20:raise TimeoutError()
            if self.reply and now-self.part>3:
                v.result(self,False)
                self.reply=False
                self.queue.put_nowait(None)
            if self.muted and not self.reply and self.tail and now>=self.tail and self.queue.empty():
                with self.lock:
                    self.muted=False
                    self.tail=0
                    self.last_voice=None
                    self.voice=False
                    v.state='正在聆听'
            if now>=due:
                data=None
                with self.lock:
                    if len(self.pending)>=32000:
                        data=bytes(self.pending[:32000])
                        del self.pending[:32000]
                if not v.allowed(): data=None
                if data or self.muted or now-due>.25:
                    block=base64.b64encode(process_pcm(data).tobytes()).decode() if data else silence
                    if v.stop.is_set():break
                    ws.send(json.dumps({'type':'input.append','input':{'audio':block}}))
                    sent+=1
                    due=max(due+1,now+.92)
                    v.stats=f'发{sent} 听{listens} 文{texts} 音{sounds}'
            try:e=json.loads(ws.recv(timeout=.04))
            except TimeoutError:continue
            last=time.monotonic()
            if e['type'] in ('session.closed','session.error','error'):raise RuntimeError('会话结束，请重试')
            if e['type']!='response.output.delta':continue
            k=e.get('kind')
            if k=='listen':
                listens+=1
                if self.reply:
                    v.result(self,True)
                    self.reply=False
                    self.queue.put_nowait(None)
                continue
            if k not in ('audio','text') or not e.get(k):continue
            if not self.reply:
                with self.lock:
                    if not self.muted:
                        self.origin=self.last_voice
                        self.v.onset(self.origin)
                        self.v.reply_text=''
                        self.v.times=[None]*3
                        v.answer=''
                    self.reply=self.muted=True
                    self.pending.clear()
                    self.tail=0
                    v.meter=0
                    v.state='正在回答'
            self.part=last
            if k=='text':
                if e[k].strip():self.mark(0)
                texts+=1
                v.answer=(v.answer+e[k])[-500:]
                v.reply_text=(v.reply_text+e[k])[:500]
                v.trace.emit(raw=v.reply_text,event='收到云端文字')
            else:
                x=np.frombuffer(base64.b64decode(e[k],validate=True),'<f4')
                if not np.isfinite(x).all():raise RuntimeError('音频格式错误')
                if len(x) and abs(x).max()>.0001:self.mark(1)
                sounds+=1
                self.queue.put_nowait((np.clip(x,-1,1)*24576).astype('<i2').tobytes())


import re

def material_action(text):
    t=re.sub(r'[，。！,、!\s]','',text.upper()).replace('Μ','U').replace('Ω','OHM')
    if not t.startswith(('查料','找料','查询物料','物料','查找物料','我手里','我现在手里')) or re.search('不要|取消|别|不是|或者|跳过',t):return
    t=re.sub(r'^(查料|找料|查询物料|物料|查找物料)(电阻|电容)?(0201|0402|0603|0805|1206|1210|2010|2512)(?=\d)',r'\1\2\3封装',t)
    pkg=re.findall(r'(?<!\d)(?:0201|0402|0603|0805|1206|1210|2010|2512)(?!\d)',t)
    if len(pkg)!=1:return
    t=t.replace(pkg[0],'封装',1)
    vals=re.findall(r'(?<![\d.])\d+(?:\.\d+)?(?:[PNU]?F|[KM]?OHM|[KM](?![A-Z]))',t)
    if len(vals)!=1:return
    kind='C' if vals[0].endswith('F') else 'R'
    if ('电容' if kind=='R' else '电阻') in t:return
    return ('material',(kind,vals[0],pkg[0]))

def decode_action(text):
    phrase=re.sub(r'[。！!，,、\s“”]','',str(text)).upper()
    if phrase in ('打开设计图','打开EDA','查看设计图'):return 'eda_open'
    if phrase in ('回到实物','返回实物','关闭设计图'):return 'eda_back'
    # Match a whole, affirmative reply. Never search for embedded commands.
    import unicodedata
    text=unicodedata.normalize('NFKC',text).strip().upper()
    lamp=re.sub(r'[。！!，,、\s“”]','',text)
    lamp=re.sub(r'^(?:好的|收到|明白)?(?:我来|我)?(?:已经|已|现在)?(?:帮你|为你|为您|帮您)?','',lamp)
    if re.fullmatch(r'(?:稍微|再|把补光灯|补光灯|亮度)?(?:调亮|亮|加亮|调高)(?:一点点?|一些|补光灯|亮度)?',lamp):return 'lamp_up'
    if re.fullmatch(r'(?:太亮了?|稍微|再|把补光灯|补光灯|亮度)?(?:调暗|暗|降低|调低)(?:一点点?|一些|补光灯|亮度)?|太亮了?',lamp):return 'lamp_down'
    level=re.fullmatch(r'(?:把|将)?(?:补光灯?|灯光|亮度|灯)(?:的?亮度)?(?:调到|调整到|调至|设置为|设为|调成|设置到|调为)?(?:百分之)?([0-9]{1,3}|[零一二两三四五六七八九十百]{1,4})%?',lamp)
    if level:
        num=level[1].translate(str.maketrans('零一二两三四五六七八九','01223456789'))
        if num=='1百':num='100'
        if re.fullmatch('[1-9]?十[1-9]?',num):
            a,b=num.split('十')
            num=(a or '1')+(b or '0')
        if num.isdigit() and int(num)<=100:return 'lamp_'+str(int(num))
        return None
    if re.fullmatch(r'(?:打开|开启|开|点亮)(?:了)?(?:补光灯|灯光|灯|补光)|补光灯已(?:打开|开启)|(?:感觉|环境|这里|光线)?(?:有点|有点太|太)暗了?|帮我补一下光',lamp):return 'lamp_on'
    if re.fullmatch(r'(?:关掉|关闭|关|熄灭)(?:了)?(?:补光灯|灯光|灯|补光)|补光灯已关闭|不用补光了',lamp):return 'lamp_off'
    query=material_action(text)
    if query:return query
    if text.strip('。！! ' )=='取消全屏':return 'shrink'
    if not text or len(text)>60 or re.search(r'[?？]|不要|不想|不能|不用|别|取消|停止|等一下|跳过|没|如何|什么|是否|吗|建议|如果|或者|例如|暂时',text):
        return None
    word=re.sub(r'[。！.!，,、\s“”"：:]','',text)
    word=re.sub(r'^(?:好的|好嘞|好吧|可以的|收到|明白了|行的|好|行|嗯|当然可以)','',word)
    word=re.sub(r'^(?:我这就|我现在|现在|我来|我)?(?:已经|正在|已|马上|这就)?(?:帮你|为你|给你|帮您|为您|给您)?(?:已经|已)?','',word)
    word=re.sub(r'(?:一下|一点|吧|了|啦|哦|完成|成功){1,3}$','',word)
    found=re.fullmatch(r'(?:请)?(?:帮我|给我)?(?:定位到|定位|找到|找一下|查找|显示|放大|切换到|跳转到)?(?:元件|位号|电容|电阻|芯片|二极管)?([A-Z]{1,8})([0-9零〇一幺二两三四五六七八九十]{1,8})(?:的?位置|在哪里|在哪儿|在哪|并放大|并且放大|放大)?',word)
    if found:
        prefix,num=found.groups()
        num=num.translate(str.maketrans('零〇一幺二两三四五六七八九','0011223456789'))
        if '十' in num:
            if not re.fullmatch('[1-9]?十[1-9]?',num):return None
            a,b=num.split('十')
            num=(a or '1')+(b or '0')
        return ('focus' if '放大' in word else 'find',prefix+num)
    if re.fullmatch(r'(?:将|把)?(?:画面|当前画面|图像|屏幕)?(?:切换到|进入|开启|打开|已|切换为|切换至|使用)?(?:全屏放大|全屏显示|全屏|放大到全屏|放大至全屏|放到最大|放大到最大|铺满屏幕|最大化)(?:模式|画面|显示)?',word):return 'fullscreen'
    if re.fullmatch(r'(?:退出全屏|关闭全屏|取消全屏|缩回|退出全屏放大)(?:模式|显示)?',word):return 'shrink'
    if re.fullmatch(r'(?:(?:将|把)?(?:当前|这个|该)?(?:画面|图像|镜头|视图|元件|位置))?(?:已|已经)?放大(?:了)?(?:当前画面|画面|图像|镜头|视图)?',word):return 'zoom'
    if re.fullmatch(r'(?:切换到|返回|回到|恢复到|恢复|缩小到)?(?:全景|缩小)(?:画面|视图|模式)?',word):return 'overview'
    if re.fullmatch(r'(?:切换|切换到|进入|转到|换到|到|继续|前往)?下(?:一|1)(?:颗|个|件)(?:元件|器件|零件|组件|电容|电阻)?',word):return 1
    if re.fullmatch(r'(?:切换|切换到|回到|返回到|退回到|退回|返回|换到)?上(?:一|1)(?:颗|个|件)(?:元件|器件|零件|组件|电容|电阻)?',word):return -1
    fixed={'重复':0,'再说一遍':0,'查看进度':'progress','查询进度':'progress','打开识料':9,'识料':9,'开始识料':9}
    if word in fixed:return fixed[word]
    match=re.fullmatch(r'(定位到|定位|找到|放大)(?:元件)?([A-Z]{1,6}[0-9]{1,6})(并放大)?',word)
    if match:return ('focus' if match[1]=='放大' or match[3] else 'find',match[2])
    return None

class PilotTalk(Talk):
    def __init__(self,owner,trace):
        super().__init__()
        self.owner=owner
        self.trace=trace
        self.revision=owner.rev
        self.since=time.monotonic()
        self.response_rev=None
        self.reply_text=''
        self.stream=None
        self.ready=False
        self.last_stats=''
        self.cue_active=False

    def allowed(self):
        return self.owner.enabled and not self.stop.is_set()

    def onset(self,origin):
        self.response_rev=self.revision if self.allowed() and origin is not None and origin>=self.since else None
        self.last_partial=''
        if self.response_rev is None:
            self.trace.emit(event='本轮仅对话',reason='缺少当前画面对应的人声起点')
        self.trace.seq+=1

    def result(self,stream,complete):
        o=self.owner
        text=self.reply_text.strip()
        rev=self.response_rev
        self.response_rev=None
        reason=''
        if not self.allowed():reason='跟踪暂停或语音关闭'
        elif rev is None or rev!=o.rev:reason='画面已变更或未检出人声'
        elif not text:reason='云端只返回音频'
        elif not complete:reason='回复中断'
        elif o.event is not None:reason='已有待执行指令'
        action=None if reason else decode_action(text)
        if not o.locked and not (isinstance(action,str) and action.startswith('lamp_')):
            reason='跟踪丢失，仅灯控'
            action=None
        if not reason and action is None:reason='普通对话或未匹配'
        self.trace.emit(raw=text,heard=text[:50],action=str(action) if action is not None else '—',event='指令就绪' if action is not None else '未执行',reason=reason)
        if reason:
            if self.allowed():o.feedback=(reason[:7],time.monotonic()+2)
            return
        o.feedback=('收到指令',time.monotonic()+1)
        o.event=(rev,action)

    def update(self,stream,now):
        o=self.owner
        if o.rev!=self.revision:
            self.revision=o.rev
            self.since=now
            self.response_rev=None
            with stream.lock:
                stream.pending.clear()
                stream.last_voice=None
                stream.voice=False
        if not self.allowed():
            o.meter=0
            return
        if self.stats!=self.last_stats:
            self.last_stats=self.stats
            self.trace.emit(event=self.stats)
        o.state={'正在聆听':'聆听中','等待回复':'等回复','正在回答':'回答中','正在播放':'播放中'}.get(self.state,self.state[:4])
        o.meter=self.meter
        if o.job and not stream.reply and not stream.muted:
            job=o.job
            if not job or job[0]!=o.rev:return
            o.job=None
            try:
                pcm=o.local_clip(job)
            except (OSError,ValueError,IndexError,KeyError):
                o.feedback=('播报缺失',now+2)
                return
            if not pcm or job[0]!=o.rev:return
            x=np.frombuffer(pcm,'<i2')
            out=np.interp(np.arange(0,len(x),2/3),np.arange(len(x)),x).astype('<i2').tobytes()
            with stream.lock:
                stream.muted=True
                stream.pending.clear()
                stream.last_voice=None
                stream.voice=False
                stream.tail=0
            stream.queue.put_nowait(out)
            stream.queue.put_nowait(None)
