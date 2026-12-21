"""Fit only the last category projections on a six-class COCO subset.
Run python train_six.py --base yolo11l.pt --data coco_v5/data.yaml --out results.
The source weights stay unmodified. The held-out split is not used to tune.
"""
from pathlib import Path
import argparse, json, torch, hashlib
from ultralytics import YOLO
CATS=['bottle','cup','laptop','cell phone','book','scissors']
def prepare(base,file):
    src=YOLO(str(base))
    select=[list(src.names.values()).index(c) for c in CATS]
    head=src.model.model[-1]
    for branch in head.cv3:
        old=branch[-1]
        new=torch.nn.Conv2d(old.in_channels,len(select),1,bias=True).to(old.weight)
        with torch.no_grad():
            new.weight.copy_(old.weight[select])
            new.bias.copy_(old.bias[select])
        branch[-1]=new
    head.nc=len(select);head.no=head.nc+4*head.reg_max;head.shape=None
    src.model.names=dict(enumerate(CATS));src.model.yaml["nc"]=len(select)
    src.save(str(file))
def projectors(model):
    return {id(p) for b in model.model[-1].cv3 for p in b[-1].parameters()}
def freeze(t):
    keep=projectors(t.model)
    for p in t.model.parameters():p.requires_grad_(id(p) in keep)
    assert len(keep)==6
    print('Trainable parameters',sum(p.numel() for p in t.model.parameters() if p.requires_grad),flush=True)
def lock_bn(t):
    for mod in t.model.model[-1].modules():
        if isinstance(mod,torch.nn.BatchNorm2d):mod.eval()
def score(file,tag,a):
    y=YOLO(str(file))
    assert list(y.names.values())==CATS
    result=y.val(data=str(a.data.resolve()),device=0,imgsz=640,batch=6,workers=0,plots=False,project=str(a.out.resolve()),name=tag)
    b=result.box
    metrics={'source':file.name,'map50':float(b.map50),'map5095':float(b.map),'ap50':{CATS[int(i)]:float(v) for i,v in zip(b.ap_class_index,b.ap50)}}
    (a.out/(tag+'.json')).write_text(json.dumps(metrics,indent=2))
    print('EVAL',tag,metrics,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    init=a.out/'init.pt'
    prepare(a.base,init);score(init,'before',a)
    m=YOLO(str(init))
    m.add_callback('on_train_start',freeze);m.add_callback('on_train_batch_start',lock_bn)
    m.train(data=str(a.data.resolve()),project=str(a.out.resolve()),name='fit',device=0,seed=42,workers=0,epochs=3,batch=8,imgsz=640,
        optimizer='AdamW',lr0=.00035,lrf=.25,warmup_bias_lr=0.,warmup_epochs=.5,cos_lr=True,amp=True,
        freeze=len(m.model.model)-1,patience=2,mosaic=0.,close_mosaic=0,degrees=5,scale=.15,translate=.03,
        fliplr=.5,hsv_h=.005,hsv_s=.15,hsv_v=.15,plots=False)
    best=Path(m.trainer.best);score(best,'after',a)
    ori=YOLO(str(init)).model.state_dict()
    trained=YOLO(str(best)).model.state_dict()
    changes=[k for k in ori if ori[k].is_floating_point() and not torch.equal(ori[k].half(),trained[k].half())]
    audit={'changed':changes,'count':len(changes),'sha256':hashlib.sha256(best.read_bytes()).hexdigest()}
    (a.out/'audit.json').write_text(json.dumps(audit,indent=2))
    print('AUDIT',len(changes),changes[:10],flush=True)
