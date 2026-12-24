"""Remote training adapter; never print the session config or credentials."""
from pathlib import Path
import os,sys,hashlib
from build import ROOT,D,R
sys.path.insert(0,str(ROOT/'v5'))
import cloud
cloud.session=os.getenv('CSI_SESSION','csion6')
cloud.d=D;cloud.r=R
def action(mode):
    if mode=='upload':
        for name in ('b6.npz','x6.npz'):cloud.send(D/name)
    if mode=='start':
        cloud.send(ROOT/'v6/train.py')
        cloud.remote("""import os,subprocess
from pathlib import Path
os.chdir('/content')
if not Path('train6.log').exists():
    p=subprocess.Popen(['bash','-c','python -u train.py --smoke && python -u train.py'],stdout=open('train6.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
    print('started',p.pid)
else: print(Path('train6.log').read_text()[-400:])""")
    if mode=='status':
        cloud.remote("from pathlib import Path;print(Path('/content/train6.log').read_text()[-510:])")
    if mode=='fetch':
        report=cloud.remote("""from pathlib import Path
import hashlib
for f in ['b6.npz','x6.npz','train.py','pred6.npz','train6.log']:
 print('CSI6',hashlib.sha256(Path('/content',f).read_bytes()).hexdigest(),' '+f)""")
        for f in ('pred6.npz','train6.log'):cloud.get(f)
        (R/'colab.sha256').write_text(''.join(l[5:]+'\n' for l in report.splitlines() if l.startswith('CSI6 ')))
    if mode in ('fetch','verify'):
        lines=(R/'colab.sha256').read_text().splitlines()
        assert [z.split()[1] for z in lines]==['b6.npz','x6.npz','train.py','pred6.npz','train6.log']
        for row in lines:
            digest,f=row.split()
            fn=(ROOT/'v6' if f.endswith('.py') else R if f.endswith('.log') else D)/f
            assert hashlib.sha256(fn.read_bytes()).hexdigest()==digest,f
        assert (R/'train6.log').read_text().strip().endswith('PASS pred6.npz')
        print('PASS: verified cloud inputs, training script, log and predictions')
if __name__=='__main__':action(sys.argv[1])
