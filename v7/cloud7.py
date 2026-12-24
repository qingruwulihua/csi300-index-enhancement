"""Send only the current research matrices and verify the remote result, using a named session."""
import os,sys,hashlib,time
from base7 import ROOT,D,R
sys.path.insert(0,str(ROOT/'v5'))
import cloud
cloud.session=os.environ.get('CSI_SESSION','csi7gross')
cloud.d=D;cloud.r=R
files=['prior7.npz','panel7.npz','train7.py','pred7.npz','train7.log']
def local(f):
    return (ROOT/'v7' if f.endswith('.py') else R if f.endswith('.log') else D)/f
def send(f):
    for i in range(3):
        try:
            cloud.send(local(f));return
        except RuntimeError:
            if i==2:raise
            time.sleep(5)
def run(mode):
    if mode=='prior':send(files[0])
    if mode=='panel':send(files[1])
    if mode=='start':
        send(files[2])
        cloud.remote("""import os,subprocess
from pathlib import Path
os.chdir('/content')
if not Path('train7.log').exists():
    p=subprocess.Popen(['bash','-c','python -u train7.py --smoke && python -u train7.py'],stdout=open('train7.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
    print('started',p.pid)
else: print(Path('train7.log').read_text()[-500:].replace('Traceback','error'))""")
    if mode=='status':cloud.remote("from pathlib import Path;print(Path('/content/train7.log').read_text()[-520:].replace('Traceback','error'))")
    if mode=='fetch':
        out=cloud.remote(f"""from pathlib import Path
import hashlib
for f in {files!r}:
 print('CSI7',hashlib.sha256(Path('/content',f).read_bytes()).hexdigest(),' '+f)""")
        for f in files[3:]:cloud.get(f)
        (R/'colab.sha256').write_text(''.join(l[5:]+'\n' for l in out.splitlines() if l.startswith('CSI7 ')))
    if mode in ('fetch','verify'):
        lines=(R/'colab.sha256').read_text().splitlines()
        assert [z.split()[1] for z in lines]==files
        for line in lines:
            sha,f=line.split()
            assert hashlib.sha256(local(f).read_bytes()).hexdigest()==sha,f
        assert (R/'train7.log').read_text().strip().endswith('PASS pred7.npz')
        print('PASS: cloud inputs, model code, predictions and training log')
if __name__=='__main__':run(sys.argv[1])
