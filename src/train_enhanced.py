"""Run from src/ with the dependencies in ../requirements.txt and FFmpeg.
1. Download detection_dataset.tar.gz from https://doi.org/10.5281/zenodo.7065974,
   coco2017labels.zip from https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip,
   and yolo11l.pt from https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11l.pt.
2. python prepare_archive.py detection_dataset.tar.gz --dest brand_full
   python prepare_six.py
   python train_enhanced.py
3. Put original videos listed in web_tests/sources.json into web_test_videos.
   python enhanced_demo.py --videos web_test_videos --brand-data brand_full --detail --output demo_detail.mp4
The two new checkpoints are local outputs. No existing checkpoint is overwritten.
"""
import hashlib, json, subprocess, sys
from pathlib import Path
from ultralytics import YOLO

def run():
    root=Path(__file__).resolve().parent
    if Path.cwd()!=root:raise ValueError('Run from src/')
    if (root/'six_l').exists() or (root/'runs/brand_v5_pilot_soft').exists():
        raise FileExistsError('Use a fresh checkout to avoid overwriting prior experiments')
    assert hashlib.sha256(Path('yolo11l.pt').read_bytes()).hexdigest()=='9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f'
    subprocess.run([sys.executable,'train_six.py','--base','yolo11l.pt','--data','coco_v5/data.yaml','--out','six_l'],check=True)
    subprocess.run([sys.executable,'dedup_brand.py'],check=True)
    data=str(root/'brand_clean/data.yaml')
    initial=root.parent/'weights/best.pt'
    m=YOLO(str(initial))
    assert list(m.names.values())==['Aquafina','Deer','Kirkland','Nestle']
    m.train(data=data,epochs=15,imgsz=640,batch=8,device=0,workers=0,seed=42,deterministic=True,
            optimizer='AdamW',lr0=.00015,lrf=.2,cos_lr=True,warmup_epochs=1,warmup_bias_lr=0.,freeze=0,patience=6,
            amp=True,close_mosaic=3,save_period=3,project=str(root/'runs'),name='brand_v5_pilot_soft',plots=True,
            degrees=90,flipud=0,fliplr=0,mosaic=.10,scale=.25,translate=.06,hsv_s=.2,hsv_v=.2)
    for tag,pt in [('initial',initial),('enhanced',m.trainer.best)]:
        result=YOLO(str(pt)).val(data=data,imgsz=640,batch=8,device=0,workers=0,plots=False,
                                 project=str(root/'eval'),name='brands_'+tag)
        report=dict(map50=float(result.box.map50),map5095=float(result.box.map),precision=float(result.box.mp),recall=float(result.box.mr))
        Path('brands_'+tag+'.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
