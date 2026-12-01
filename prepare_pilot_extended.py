from pathlib import Path
import tarfile, collections, json
from prepare_archive import split_ids, NAMES

root=Path('extended_dataset').resolve()
heldout={int(p.stem)//100 for p in Path('smoke_dataset/images/val').glob('*.jpg')}
old_train={p.stem for p in Path('smoke_dataset/images/train').glob('*.jpg')}
labels={}
split={}
counts=collections.Counter()
objects=collections.defaultdict(collections.Counter)
ids=collections.defaultdict(list)
for s in ('train','val'):
    (root/'images'/s).mkdir(parents=True,exist_ok=True)
    (root/'labels'/s).mkdir(parents=True,exist_ok=True)
with tarfile.open('detection_dataset.tar.gz','r|gz') as t:
    try:
        for m in t:
            if not m.isfile(): continue
            p=Path(m.name)
            if 'ImageSets' in p.parts and p.stem in ('train','val'):
                split[p.stem]=t.extractfile(m).read().decode().splitlines()
            elif 'Labels' in p.parts:
                labels[p.stem]=t.extractfile(m).read()
            elif 'JPEGImages' in p.parts:
                if 'allowed' not in locals():
                    allowed,_=split_ids(split['train'],split['val'])
                if p.stem not in allowed or p.stem not in labels: continue
                s='val' if int(p.stem)//100 in heldout else 'train'
                if s=='val' and p.stem in old_train: raise ValueError('Prior train leak')
                if counts[s]>={'train':750,'val':150}[s]: continue
                data=t.extractfile(m).read()
                if len(data)!=m.size: raise EOFError
                (root/'images'/s/p.name).write_bytes(data)
                (root/'labels'/s/(p.stem+'.txt')).write_bytes(labels[p.stem])
                counts[s]+=1
                ids[s].append(p.stem)
                for row in labels[p.stem].decode().splitlines():
                    objects[s][NAMES[int(row.split()[0])]]+=1
                if counts['train']>=750 and counts['val']>=150: break
    except (EOFError,tarfile.ReadError): pass
assert not set(ids['train'])&set(ids['val'])
assert not old_train&set(ids['val'])
assert counts['train']>=500 and counts['val']>=80, counts
(root/'data.yaml').write_text('path: '+root.as_posix()+'\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES)))
report={'images':dict(counts),'objects':{k:dict(v) for k,v in objects.items()},'validation':'internal grouped holdout from original train set, not official validation','ids':dict(ids)}
(root/'split_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='ids'},indent=2))
