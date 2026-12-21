"""Rebuild COCO dataset from published annotations with fixed old validation and untouched test."""
import collections, concurrent.futures, json, random, sys, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT
sys.path.insert(0,str(REPO))
import prepare_coco_subset as base
base.ROOT=ROOT/'coco_v5'
ARCHIVE=ROOT/'coco2017labels.zip'
old=json.loads((REPO/'results_v4/coco_manifest.json').read_text())
C=base.CLASSES
def pick(z,source,split,existing,exclude,quotas,negatives,seed):
    paths={Path(p).stem:p for p in z.namelist() if p.startswith('coco/labels/'+source+'2017/') and p.endswith('.txt')}
    ids=sorted(paths)
    random.Random(seed).shuffle(ids)
    chosen={}; counts=collections.Counter()
    def add(i):
        label,cats=base.remap(z.read(paths[i]))
        chosen[i]=(source,split,i,label,cats); counts.update(cats)
    for i in existing:
        if i not in paths: raise ValueError('Missing existing image '+i)
        add(i)
    neg=0
    for i in ids:
        if i in chosen or i in exclude: continue
        if all(counts[c]>=quotas.get(c,0) for c in C) and neg>=negatives:break
        label,cats=base.remap(z.read(paths[i]))
        if cats and any(counts[c]<quotas.get(c,0) for c in cats):
            chosen[i]=(source,split,i,label,cats);counts.update(cats)
        elif not cats and neg<negatives:
            chosen[i]=(source,split,i,label,cats);neg+=1
    print('Selected',split,len(chosen),dict(counts),'negatives',neg,flush=True)
    return list(chosen.values())
def fetch(j):
    import cv2,numpy as np,urllib.request,time
    source,split,i,label,cats=j
    image=base.ROOT/'images'/split/(i+'.jpg')
    ann=base.ROOT/'labels'/split/(i+'.txt')
    url=f'https://s3.amazonaws.com/images.cocodataset.org/{source}2017/{i}.jpg'
    for attempt in range(3):
        try:
            if not image.exists():
                with urllib.request.urlopen(url,timeout=18) as r:data=r.read()
                if cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR) is None:raise ValueError('bad image')
                image.write_bytes(data)
            ann.write_text(label.strip()+'\n' if label.strip() else '',encoding='ascii')
            return dict(split=split,id=i,source=source,classes=[C[c] for c in sorted(cats)],url=url),None
        except Exception as e:
            if attempt==2:return None,dict(split=split,id=i,error=str(e))
            time.sleep(1+attempt)
def main():
    for split in ('train','val','test'):
        for kind in ('images','labels'):(base.ROOT/kind/split).mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        train=pick(z,'train','train',old['train'],set(),{c:(500 if c in (73,76) else 400) for c in C},160,225)
        val=pick(z,'val','val',old['val'],set(),{},0,226)
        test=pick(z,'val','test',[],set(old['val']),{c:45 for c in C},25,227)
    jobs=val+test+train
    assert len({j[2] for j in jobs})==len(jobs)
    records=[];failed=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for n,(r,f) in enumerate(pool.map(fetch,jobs),1):
            if r: records.append(r)
            if f: failed.append(f)
            if n%100==0:print(n,'/',len(jobs),'successful',len(records),'failed',len(failed),flush=True)
    counts={s:dict(collections.Counter(c for r in records if r['split']==s for c in r['classes'])) for s in ('train','val','test')}
    report=dict(images=dict(collections.Counter(r['split'] for r in records)),counts=counts,records=records,failures=failed,old_validation_complete=all(any(r['id']==i and r['split']=='val' for r in records) for i in old['val']))
    (base.ROOT/'manifest.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ('records','failures')},'failures',len(failed),flush=True)
    if failed: raise RuntimeError('Some files failed, rerun to resume')
    if not report['old_validation_complete']:raise RuntimeError('Old validation incomplete')
    (base.ROOT/'data.yaml').write_text('path: '+base.ROOT.as_posix()+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'+''.join(f'  {base.IDS[c]}: {n}\n' for c,n in C.items()))
if __name__=='__main__':main()
