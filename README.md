# HW4 矿泉水瓶检测

基于 YOLO11n 迁移学习，识别 Aquafina、Deer、Kirkland、Nestle 四种品牌。两阶段各训练 12 轮，第二阶段使用 750 张训练图、150 张内部留出图，RTX 5060 GPU。

`best.pt` 为训练权重；`demo.mp4` 为实拍多物品演示（YOLO11n 通用预训练权重，非本次自训练权重），`demo_brand_live.mp4` 为自训练品牌模型实拍对照，`demo_dataset.mp4` 为原留出图验证演示。CSV 和 JSON 文件为实验记录。

```bash
pip install -r requirements.txt
python demo.py --weights best.pt --source your_video.mp4
# 相机：--source 0
```

内部验证 mAP50 为 86.84%，precision 为 90.87%，recall 为 75.64%。置信度 0.25、IoU≥0.5 时，原图及 90°、180°、270° 旋转图的召回率分别为 82.80%、17.63%、71.40%、19.14%。

实拍视频 IMG_1688.MP4 共 309 帧、10.3 秒。通用模型限定瓶子、剪刀、笔记本电脑、书四类，阈值 0.35，292 帧有检测输出；自训练品牌模型阈值 0.25，76 帧有输出，未见品牌可能误分类。检测输出不等于正确识别率。自训练模型仅覆盖四种水瓶品牌，横放漏检较多，未测试官方独立验证集。

数据来源：[Xie、Chen、Dames (2022)，CC BY 4.0](https://doi.org/10.5281/zenodo.7065974)；初始权重：Ultralytics YOLO11n。代码和权重采用 AGPL-3.0。

复现训练：下载 `detection_dataset.tar.gz`，依次运行 `prepare_archive.py detection_dataset.tar.gz --dest smoke_dataset --smoke`、`prepare_pilot_extended.py`、`train_pilot.py`、`train_extended.py`；使用兼容 CUDA 的 PyTorch。

本作业使用 AI 辅助完成。
