# 实验记录与复现

## 训练

- 物品模型：COCO 2017 六类人工标注，训练 1349 张、验证 163 张，训练与验证 ID 不重叠。YOLO11s 公开预训练权重初始化，保留对应分类头行，冻结前 10 层，AdamW、640 输入、batch 16、8 epochs、初始学习率 0.00006。初始化 mAP50 56.51%，本次训练后独立复测 52.65%，较此前自训练 YOLO11n 45.43% 提高，但未超过本版初始化基准。156 个参数张量发生实际更新。
- 品牌模型：在原品牌模型（brand_base.pt）上使用原数据发布者 train split 的 900 张图像及 0/90/180/270 度旋转增强，val split 的 240 张图像验证。YOLO11n、416 输入、batch 32、8 epochs。最后一轮日志 mAP50 80.65%。四种旋转测试见 angle_summary.json。
- COCO 2017 标注来源：https://cocodataset.org/ ，转换后的 YOLO 标签来自 https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip 。图像用于本地训练，不随仓库分发。
- 品牌图像：Xie, Chen & Dames (2022)，https://doi.org/10.5281/zenodo.7065974 （CC BY 4.0）。品牌验证视频展示真实留出照片与合成旋转的模型预测，非现场录像。
- 初始模型：https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt 。代码及模型权重采用 AGPL-3.0。

## 复现

准备 Python 3.10、CUDA PyTorch 及 requirements.txt 依赖；下载上述 COCO 标签压缩包和 yolo11s.pt 至当前目录。依次运行：

```bash
python prepare_coco_subset.py
python prepare_coco_v4.py
python train_objects_v4.py
```

品牌原始归档为 detection_dataset.tar.gz，使用随仓库提供的此前已训练权重 brand_base.pt：

```bash
python prepare_archive.py detection_dataset.tar.gz --dest full_bottle_dataset
python prepare_brand_rotation.py
python train_brand_v2.py
python evaluate_angles.py --weights runs/brand_v2/weights/best.pt --dataset brand_rotation --out brand_v2_eval
```

训练日志、指标、划分清单和参数变化核验文件见 results_v4/。视频渲染需要 FFmpeg。用户实拍源视频由用户提供；公开视频源可从 web_tests/sources.json 中的 url 获取，并按 path 放置。网络测试每段最多使用前 12 秒，采样至约 15 FPS，保留所有采样帧的预测结果（包括漏检）。视频静音并添加检测框、名称、置信度及出处。各衍生视频采用对应原视频许可证，见 web_tests/SOURCES.md；预测计数不是人工标注的准确率。
