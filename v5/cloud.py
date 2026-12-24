"""Utilities for an already allocated Colab CLI session. Suppress CLI diagnostics with URLs."""
from pathlib import Path
import subprocess,hashlib,os,sys,time,tempfile,concurrent.futures as cf
root=Path(__file__).resolve().parents[1]
d=root/'data/v5'; r=root/'reports/v5'
session=os.getenv('CSI_SESSION','csi5dec')
def call(cmd,*args,stdin=None,timeout=85,retry=3):
    for i in range(retry):
        try:
            a=subprocess.run(['colab',cmd,'-s',session,*args],capture_output=True,input=stdin,text=True,timeout=timeout)
            if a.returncode==0 and 'Traceback' not in a.stdout:return a.stdout
        except subprocess.TimeoutExpired:pass
        time.sleep(2)
    raise RuntimeError(f'{cmd} failed after {retry} tries')
def remote(s):
    out=call('exec','--timeout','40',stdin=s,timeout=55)
    print('\n'.join(l for l in out.splitlines() if 'https:' not in l and len(l)<500),flush=True)
    return out
def send(path):
    p=Path(path);x=p.read_bytes()
    sha=hashlib.sha256(x).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        def up(i):
            part=Path(td)/(p.name+'.%03d'%i)
            part.write_bytes(x[i*7000000:(i+1)*7000000])
            call('upload',str(part),'/content/'+part.name,timeout=110,retry=4)
            print(part.name,flush=True)
        n=(len(x)+6999999)//7000000
        with cf.ThreadPoolExecutor(4) as exe:list(exe.map(up,range(n)))
        remote(f"""from pathlib import Path
import hashlib
p=Path('/content/{p.name}')
data=b''.join(Path(str(p)+'.%03d'%i).read_bytes() for i in range({n}))
assert hashlib.sha256(data).hexdigest()=='{sha}'
p.write_bytes(data)
del data
print('verified',p,'{sha}')""")
def launch(name):
    src=(root/'v5'/(name+'.py')).read_text()
    remote(f"""from pathlib import Path
import subprocess,os
os.chdir('/content')
assert not Path('{name}.py').exists() or Path('{name}.py').read_text()=={src!r}
Path('{name}.py').write_text({src!r})
if not Path('{name}.log').exists():
    p=subprocess.Popen(['bash','-c','python -u {name}.py --smoke && python -u {name}.py'],stdout=open('{name}.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
    print('launched',p.pid)
else:print(Path('{name}.log').read_text()[-500:])""")
def get(fn):
    out=(r if fn.endswith('.log') else d)/fn
    call('download','/content/'+fn,str(out))
    print(fn,out.stat().st_size)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='status':
        remote("""from pathlib import Path
for f in Path('/content').glob('*.log'):print(f.name,f.read_text()[-620:])
print([(f.name,f.stat().st_size) for f in Path('/content').glob('*.npz')])""")
    else:
        for arg in sys.argv[2:]:{'send':send,'launch':launch,'get':get}[cmd](arg)
