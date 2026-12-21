"""Expand the training split while keeping the evaluation images unchanged."""
import json, shutil, zipfile, concurrent.futures, collections
from pathlib import Path
import prepare_coco_subset as base
base.ROOT=Path("coco_v4").resolve()
src=Path("coco_subset")
for kind in ("images","labels"):
    for split in ("train","val"):
        (base.ROOT/kind/split).mkdir(parents=True,exist_ok=True)
        for f in (src/kind/split).glob("*"):
            if f.is_file() and "_r" not in f.stem:
                shutil.copy2(f,base.ROOT/kind/split/f.name)
jobs=[]
with zipfile.ZipFile("coco2017labels.zip") as z:
    for ident,label,cats in base.select(z,"train",280):
        jobs.append(("train",ident,label,cats))
counts=collections.Counter()
records=[]
fail=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
    for i,f in enumerate(concurrent.futures.as_completed([pool.submit(base.fetch,j) for j in jobs]),1):
        split,ident,cats,url=f.result()
        if cats:
            counts.update(cats)
            records.append(ident)
        else:
            fail.append((ident,url))
        if i%100==0: print("train",i,"/",len(jobs),"valid",len(records),flush=True)
assert min(counts.values())>=240,(counts,fail[:5])
val={p.stem for p in (base.ROOT/"images/val").glob("*.jpg")}
assert not val.intersection(records)
(base.ROOT/"data.yaml").write_text("path: "+base.ROOT.as_posix()+"\ntrain: images/train\nval: images/val\nnames:\n"+"".join(f"  {base.IDS[c]}: {n}\n" for c,n in base.CLASSES.items()))
manifest={"train":sorted(records),"val":sorted(val),"counts":{base.CLASSES[c]:v for c,v in counts.items()},"failures":fail}
(base.ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
print("READY",len(records),len(val),manifest["counts"],flush=True)
