"""Balanced subset of real brand data with explicit 90-degree rotations."""
import random,collections,json
from pathlib import Path
import cv2
import numpy as np
root=Path('brand_rotation').resolve()
src=Path('full_bottle_dataset')
names=['Aquafina','Deer','Kirkland','Nestle']

def rotate(img,rows,turns):
    rows=rows.copy()
    for _ in range(turns):
        img=cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)
        x,y,w,h=rows[:,1:].T.copy()
        rows[:,1:]=np.stack([1-y,x,h,w],axis=1)
    return img,rows

def main():
    a=np.array([[2,.2,.3,.1,.4]])
    im=np.zeros((12,24,3),np.uint8)
    r,b=rotate(im,a,1)
    assert r.shape==(24,12,3) and np.allclose(b,[[2,.7,.2,.4,.1]])
    assert np.allclose(rotate(im,a,4)[1],a)
    records={}
    for split,num in [('train',900),('val',240)]:
        for kind in ['images','labels']:(root/kind/split).mkdir(parents=True,exist_ok=True)
        paths=sorted((src/'images'/split).glob('*.jpg'))
        random.Random(42 if split=='train' else 43).shuffle(paths)
        chosen=paths[:num]
        records[split]=[p.stem for p in chosen]
        counts=collections.Counter()
        for i,p in enumerate(chosen):
            img=cv2.imread(str(p)); assert img is not None
            rows=np.array([[float(x) for x in row.split()] for row in (src/'labels'/split/(p.stem+'.txt')).read_text().splitlines()],float).reshape(-1,5)
            turns=(i%4) if split=='train' else 0
            img,rows=rotate(img,rows,turns)
            scale=min(1,640/max(img.shape[:2]))
            if scale<1:img=cv2.resize(img,(round(img.shape[1]*scale),round(img.shape[0]*scale)))
            assert cv2.imwrite(str(root/'images'/split/p.name),img)
            (root/'labels'/split/(p.stem+'.txt')).write_text('\n'.join(str(int(r[0]))+' '+' '.join(f'{v:.7f}' for v in r[1:]) for r in rows)+'\n')
            counts.update(int(r[0]) for r in rows)
        print(split,len(chosen),dict(counts),flush=True)
    assert not set(records['train'])&set(records['val'])
    (root/'data.yaml').write_text('path: '+root.as_posix()+'\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(names)))
    (root/'manifest.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
