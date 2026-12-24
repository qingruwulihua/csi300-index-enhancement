from cloud import *
files=['network.py','early.py','tree5.py','resume.py','panel5.npz','daily23.npz','feat5.npz','net5.npz','fill23.npz','tree5.npz','network.log','early.log','tree5.log','resume.log']
def verify():
    lines=(r/'colab.sha256').read_text().splitlines()
    assert len(lines)==len(files)
    for fn,line in zip(files,lines):
        dest=(root/'v5' if fn.endswith('py') else r if fn.endswith('log') else d)/fn
        assert line==hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+fn,fn
    print('PASS:',len(lines),'cloud artifacts verified')
if __name__=='__main__':
    if '--fetch' in sys.argv:
        for i in range(25):
            try:
                call('download','/content/net5.npz',str(d/'net5.npz'),retry=1)
                break
            except RuntimeError:time.sleep(10)
        else:raise RuntimeError('check training status')
        get('resume.log');get('network.log')
        report=remote(f"""import hashlib
from pathlib import Path
for fn in {files!r}:
 print('CSI5',hashlib.sha256(Path(fn).read_bytes()).hexdigest(),' '+fn)""")
        (r/'colab.sha256').write_text(''.join(s[5:]+'\n' for s in report.splitlines() if s.startswith('CSI5 ')))
    verify()
