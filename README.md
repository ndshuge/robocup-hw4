# HW4 日常物品目标检测

使用 RTX 5060 对 YOLO11 进行迁移学习。物品模型支持瓶子、水杯、笔记本电脑、手机、书、剪刀；品牌模型支持 Aquafina、Deer、Kirkland、Nestle。

- `objects_best.pt`：六类物品，1,349 张训练图、163 张验证图，8 轮微调，mAP50 52.65%。
- `best.pt`：四品牌模型，900 张旋转增强训练图、240 张官方验证集子集，8 轮增训，mAP50 80.65%（训练日志）。
- `demo.mp4`：自训练物品模型实拍检测；`demo_dataset.mp4`：自训练品牌模型留出照片及旋转测试；`web_tests/`：七段授权素材检测与记录。

```bash
pip install -r requirements.txt
python demo.py --weights objects_best.pt --source your_video.mp4
python demo.py --weights best.pt --source your_video.mp4
```

品牌模型原图及 90°、180°、270° 旋转图召回率分别为 75.09%、66.06%、71.36%、67.27%（IoU≥0.5，置信度 0.25）。物品模型六类验证 AP50 均非零；实拍及网络视频存在漏检和误检，摇晃水瓶片段未检出。图片旋转不等同于真实摆放角度；未见品牌可能误分类。

数据、复现方式、授权视频署名及模型训练记录见 [实验说明](EXPERIMENTS.md)。代码与模型采用 AGPL-3.0，视频按各自素材许可发布。

本作业使用 AI 辅助完成。
