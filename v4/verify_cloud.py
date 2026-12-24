from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
lines=(root/'reports/v4/colab.sha256').read_text().splitlines()
assert len(lines)==14
for line in lines:
    digest,fn=line.split()
    d='v4' if fn.endswith('.py') else 'reports/v4' if fn.endswith('.log') else 'data/v4'
    assert hashlib.sha256((root/d/fn).read_bytes()).hexdigest()==digest,fn
print('PASS 14 remote/local SHA-256 comparisons')
