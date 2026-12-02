"""Download a reproducible six-class subset from COCO 2017 human annotations."""
import collections,concurrent.futures,json,random,urllib.request,zipfile
from pathlib import Path
import cv2
import numpy as np

CLASSES={39:'bottle',41:'cup',63:'laptop',67:'cell phone',73:'book',76:'scissors'}
IDS={c:i for i,c in enumerate(CLASSES)}
ROOT=Path('coco_subset').resolve()

def remap(raw):
    lines=[]
    present=set()
    for row in raw.decode().splitlines():
        parts=row.split()
        if not parts: continue
        c=int(parts[0])
        if c not in IDS:continue
        if len(parts)!=5: raise ValueError('Not YOLO box annotations')
        vals=list(map(float,parts[1:]))
        if not all(0<=v<=1 for v in vals): continue
        lines.append(str(IDS[c])+' '+' '.join(parts[1:]))
        present.add(c)
    return '\n'.join(lines)+'\n',present

def select(archive,split,quota):
    names=[x for x in archive.namelist() if x.startswith('coco/labels/'+split+'2017/') and x.endswith('.txt')]
    random.Random(42 if split=='train' else 43).shuffle(names)
    counts=collections.Counter(); result=[]
    for name in names:
        text,cats=remap(archive.read(name))
        if not any(counts[c]<quota for c in cats):continue
        result.append((Path(name).stem,text,cats))
        counts.update(cats)
        if all(counts[c]>=quota for c in CLASSES):break
    print(split,'selected',len(result),'class counts',dict(counts),flush=True)
    return result

def fetch(job):
    split,ident,label,cats=job
    image=ROOT/'images'/split/(ident+'.jpg')
    ann=ROOT/'labels'/split/(ident+'.txt')
    url=f'https://s3.amazonaws.com/images.cocodataset.org/{split}2017/{ident}.jpg'
    for attempt in range(2):
        try:
            if not image.exists():
                with urllib.request.urlopen(url,timeout=8) as r:data=r.read()
                if cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR) is None:raise ValueError('Invalid image')
                image.write_bytes(data)
            ann.write_text(label,encoding='ascii')
            return split,ident,cats,url
        except Exception as e:
            if attempt: return split,ident,set(),str(e)
    return split,ident,set(),'failed'
def main():
    assert remap(b'39 .5 .5 .3 .4\n0 .5 .5 .1 .1\n76 .2 .2 .1 .1')[1]=={39,76}
    jobs=[]
    with zipfile.ZipFile('coco2017labels.zip') as z:
        for split,quota in [('train',130),('val',35)]:
            for kind in ['images','labels']:(ROOT/kind/split).mkdir(parents=True,exist_ok=True)
            jobs.extend((split,ident,label,cats) for ident,label,cats in select(z,split,quota))
    counts=collections.defaultdict(collections.Counter);records=[];fail=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        futures=[pool.submit(fetch,j) for j in jobs]
        for i,f in enumerate(concurrent.futures.as_completed(futures),1):
            split,ident,cats,url=f.result()
            if cats:
                counts[split].update(cats);records.append({'split':split,'id':ident,'url':url,'classes':[CLASSES[c] for c in sorted(cats)]})
            else:fail.append({'id':ident,'error':url})
            if i%100==0:print('Downloaded',i,'/',len(jobs),'valid',len(records),flush=True)
    assert {r['id'] for r in records if r['split']=='train'}.isdisjoint({r['id'] for r in records if r['split']=='val'})
    assert all(counts[s][c]>=20 for s in ('train','val') for c in CLASSES),(counts,fail[:5])
    (ROOT/'data.yaml').write_text('path: '+ROOT.as_posix()+'\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {IDS[c]}: {n}\n' for c,n in CLASSES.items()))
    report={'counts':{s:{CLASSES[c]:v for c,v in ctr.items()} for s,ctr in counts.items()},'images':dict(collections.Counter(r['split'] for r in records)),'records':sorted(records,key=lambda r:(r['split'],r['id'])),'failures':fail}
    (ROOT/'manifest.json').write_text(json.dumps(report,indent=2))
    print('FINAL',report['images'],report['counts'],'failures',len(fail),flush=True)
if __name__=='__main__':main()
