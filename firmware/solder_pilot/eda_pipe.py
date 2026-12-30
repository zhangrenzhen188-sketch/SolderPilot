import sys,os,time
from pathlib import Path
FRAME=Path('/tmp/solderpilot-eda.jpg')
if __name__=='__main__':
    tmp=FRAME.with_suffix('.%d.tmp'%os.getpid())
    try:
        while True:
            line=sys.stdin.buffer.readline(12)
            if not line:break
            size=int(line)
            if not 0<size<=3000000:break
            data=sys.stdin.buffer.read(size)
            if len(data)!=size or not data.startswith(b'\xff\xd8'):break
            with tmp.open('wb') as f:
                os.chmod(tmp,0o600)
                f.write(data)
            os.replace(tmp,FRAME)
            print('OK',flush=True)
    finally:
        if tmp.exists():tmp.unlink()
