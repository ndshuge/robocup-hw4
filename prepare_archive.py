"""Prepare the authors' actual Darknet-format archive without split leakage."""
from pathlib import Path
import argparse
import collections
import tarfile
import json

NAMES=['Aquafina','Deer','Kirkland','Nestle']

def split_ids(train,val):
    val=set(val)
    return set(train)-val,val

def read_archive(path, dest, smoke=False):
    dest=Path(dest).resolve()
    split={}
    labels={}
    images={}
    with tarfile.open(path,'r|gz') as tar:
        try:
            for member in tar:
                if not member.isfile():
                    continue
                parts=Path(member.name).parts
                name=Path(member.name).stem
                if 'ImageSets' in parts and name in ('train','val'):
                    split[name]=tar.extractfile(member).read().decode().splitlines()
                elif 'Labels' in parts:
                    labels[name]=tar.extractfile(member).read()
                elif 'JPEGImages' in parts:
                    # Read the complete member before recording it.
                    data=tar.extractfile(member).read()
                    if len(data)!=member.size:
                        raise EOFError('incomplete image')
                    if smoke and len(images)>=260:
                        break
                    images[name]=data
        except (EOFError,tarfile.ReadError):
            if not smoke:
                raise
    train,val=split_ids(split['train'],split['val'])
    if smoke:
        # A smoke split from train-only images; never call it official validation.
        candidates=sorted(set(images)&train&set(labels),key=lambda x:int(x))
        groups=collections.defaultdict(list)
        for ident in candidates:
            groups[int(ident)//100].append(ident)
        keys=sorted(groups)
        val_keys=set(keys[::5])
        val={i for k in val_keys for i in groups[k]}
        train=set(candidates)-val
        if not train or not val:
            raise ValueError('Not enough distinct image groups for smoke split')
    elif len(set(images)&val)!=len(val):
        raise ValueError('Official validation images missing')
    report={}
    for name,ids in [('train',train),('val',val)]:
        im=dest/'images'/name
        la=dest/'labels'/name
        im.mkdir(parents=True,exist_ok=True)
        la.mkdir(parents=True,exist_ok=True)
        counts=collections.Counter()
        selected=sorted(set(images)&ids&set(labels))
        for ident in selected:
            rows=labels[ident].decode().splitlines()
            for row in rows:
                cls,*coords=row.split()
                if int(cls) not in range(4) or len(coords)!=4 or any(not 0<=float(x)<=1 for x in coords):
                    raise ValueError('Invalid annotation '+ident)
                counts[NAMES[int(cls)]]+=1
            (im/(ident+'.jpg')).write_bytes(images[ident])
            (la/(ident+'.txt')).write_bytes(labels[ident])
        report[name]={'images':len(selected),'objects':dict(counts)}
    if not report['train']['images'] or not report['val']['images']:
        raise ValueError('Empty split')
    (dest/'data.yaml').write_text('path: '+dest.as_posix()+'\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {name}\n' for i,name in enumerate(NAMES)),encoding='utf-8')
    report['validation']='internal smoke split' if smoke else 'official validation'
    (dest/'split_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    p.add_argument('--dest',default='dataset')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    read_archive(args.archive,args.dest,args.smoke)
