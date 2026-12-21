"""Filter exact byte duplicates before comparing new and previous brand checkpoints."""
from pathlib import Path
from collections import Counter
import hashlib,json
root=Path(__file__).resolve().parent
src=root/'brand_full'
out=root/'brand_clean'
out.mkdir(exist_ok=True)
seen={}
audit={}
for split in ('train','val'):
    keep=[]; excluded=[]; count=Counter()
    for f in sorted((src/'images'/split).glob('*.jpg')):
        sha=hashlib.sha256(f.read_bytes()).hexdigest()
        if sha in seen:
            excluded.append([f.name,seen[sha]])
            continue
        seen[sha]=split+'/'+f.name
        labels=(src/'labels'/split/(f.stem+'.txt')).read_text().splitlines()
        count.update(int(t.split()[0]) for t in labels if t.strip())
        keep.append(f.as_posix())
    audit[split]={'n':len(keep),'excluded':excluded,'boxes':dict(count)}
    assert set(count)=={0,1,2,3}
    (out/(split+'.txt')).write_text('\n'.join(keep)+'\n')
assert audit['train']['n']==3972 and audit['val']['n']==861
(out/'audit.json').write_text(json.dumps(audit,indent=2))
(out/'data.yaml').write_text('path: '+out.as_posix()+'\ntrain: train.txt\nval: val.txt\nnames:\n'+(src/'data.yaml').read_text().split('names:\n')[1])
print({s:(a['n'],a['boxes']) for s,a in audit.items()})
