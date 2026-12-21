from pathlib import Path
from ultralytics import YOLO
if __name__=='__main__':
    m=YOLO(str(Path(__file__).resolve().parents[1]/'weights/brand_base.pt'))
    m.train(data=str(Path('brand_rotation/data.yaml').resolve()),epochs=8,imgsz=416,batch=32,device=0,workers=0,seed=42,degrees=25,flipud=.2,warmup_epochs=1,close_mosaic=2,project=str(Path('runs').resolve()),name='brand_v2',plots=False)
