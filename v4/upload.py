import subprocess,sys,hashlib,concurrent.futures,tempfile
from pathlib import Path
p=Path(sys.argv[1])
data=p.read_bytes()
with tempfile.TemporaryDirectory() as td:
    def send(i):
        part=Path(td)/(p.name+'.%03d'%i)
        part.write_bytes(data[i*8000000:(i+1)*8000000])
        for _ in range(4):
            try:
                if subprocess.run(['colab','upload','-s','csi4dec',str(part),'/content/'+part.name],capture_output=True,timeout=110).returncode==0:
                    print(i,flush=True);return
            except subprocess.TimeoutExpired:pass
        raise RuntimeError(i)
    n=(len(data)+7999999)//8000000
    with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(send,range(n)))
    print(f"""from pathlib import Path
import hashlib
p=Path('/content/{p.name}')
data=b''.join(Path(str(p)+'.%03d'%i).read_bytes() for i in range({n}))
assert hashlib.sha256(data).hexdigest()=='{hashlib.sha256(data).hexdigest()}'
p.write_bytes(data)
print('verified',p,len(data))""")
