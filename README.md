# 图像分析与机器学习 · 四组视觉实验

本仓库提供分类、表征学习、目标检测、人体分割与姿态估计的实验代码。数据、训练权重和临时运行文件保存在仓库外。浮点运算和 GPU 调度可能使不同机器的结果略有差别。

## 快速开始

建议使用 Python 3.12、PyTorch 2.8.0、torchvision 0.23.0 和 CUDA 12.8。正式运行需要支持 BF16 的 NVIDIA 显卡。请在独立环境中运行，给数据和权重预留至少 20 GB。若基础镜像已经包含对应版本 PyTorch，可跳过第一行。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python run.py 1234 --prepare
```

首次添加 `--prepare` 会下载对应的原始数据与官方权重、校验及解压。单独复现某一题可把 1234 换成题号。数据齐备后执行 `python run.py 1` 等命令。仅需测试流程时用 `python run.py 1234 --smoke`，第二题此模式使用合成张量，其他题使用少量图片。测试输出只用于核验代码，不能作为正式结果。

- 默认输入在项目同级的 `data/`，可用环境变量 `IAML_DATA` 重新指定。训练权重位于其中的 `weights/`。
- 正式输出在数据目录同级的 `results/`，可用 `IAML_OUT` 指定新目录。重复运行同一题会更新该题文件。每次保留标准输出、环境、代码 SHA-256、用时、划分、指标和图像。测试输出独立存入 `check/`。
- 默认随机种子为 20261231，见 subsets.py 和 common.py。相同组内重新初始化随机状态。默认不启用 cuDNN 自动选算法。所有计时先预热，CUDA 同步后取中位数。FLOPs 为 PyTorch FlopCounterMode 支持的算子，乘加按两次浮点运算计。峰值显存扣除常驻数据等基线并加回模型参数、缓冲区，同时留存进程峰值。

## 实验入口

| 题号 | 文件 | 关键对照 | 主要输出 |
|---|---|---|---|
| 1 | classify.py | ResNet-18 与 DeiT-Tiny，20% 与全量，随机初始化与微调 | Top-1、遮挡与重排、Grad-CAM 和 CLS 注意力 |
| 2 | represent.py | AE 与两档温度 SimCLR，同骨干监督训练 | 三档线性探测、余弦 20-NN、t-SNE、ROC |
| 3 | detect.py | Faster R-CNN、SSDLite 与 DETR，网球场景微调 | COCO AP、重叠漏检、重复框、Query 分布 |
| 4 | human.py | U-Net 空洞率、SegFormer、SAM 提示，坐标与热图、对称翻转和 FP16 | mIoU、Dice、边界 F1、分部位 PCK 和速度 |

### 评测约定

1. [Imagenette 160](https://github.com/fastai/imagenette) 按类四舍五入抽取训练样本，统一缩放至 224×224。最后一轮模型用于评测。局部遮挡用通道均值填充，4×4 重排使用相同随机序列。模型分别使用 [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 和 [timm DeiT-Tiny](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k)。
2. [STL-10](https://cs.stanford.edu/~acoates/stl10/) 无标签集无放回抽取 20,000 张，三档标签从各类同一排列取前 10、50、500 张。线性标准化只拟合对应训练集。飞机为正常类，其余为阳性异常类。中心仅由训练集飞机构成。异常分值越高表示越异常。
3. [COCO 2017](https://cocodataset.org/#download) 的 val 全集用于三模型统一测试，保留各自原生预处理。基准耗时以同一首张图单图推理计，不含磁盘读取和外部处理器，torchvision 内置变换计入。使用 [Faster R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html)、[SSDLite](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) 和 [DETR](https://huggingface.co/facebook/detr-resnet-50)。额外从 train 抽取含网球拍的 200 张，160/40 分开，冻结 Faster R-CNN 主干，保留全部类别标注。场景实验与 COCO 主评测分别报告。预训练可能见过 train 图片，迁移结果仅作域内适配参考。
4. COCO 中恰好一人、非 crowd、有掩码、标注关键点至少 8 个且面积比例至少 5%。掩码与关节共享图像 ID。分割使用整图，姿态使用向外扩 10% 的真值框，PCK 距离在归一化正方形中计算。边界匹配用 2 像素切比雪夫半径。 [SAM](https://huggingface.co/facebook/sam-vit-base) 点提示从真值掩码距离变换选取，框来自检测器，漏检按空掩码计。点提示是交互上界参考，框计时含检测，三种提示均重新编码。

## 附加分析

执行第一题后运行 `python paired.py`，对 3,925 张验证图像按图配对重抽样 5,000 次，计算准确率差的 95% 区间和双侧精确 McNemar 检验，并从模型正确性组合中选取不同类别图像。执行第二题后运行 `python centers.py`，轮流将十个类别作为正常类，比较相同中心距离评分下的 AUROC 及类内外余弦相似度。执行第四题后运行 `python occlusion.py`，对比 COCO 可见性标记 v=1 与 v=2 的 PCK。汇总图可用 `python plots.py` 生成。

## 来源和复核

全部下载地址及 Hugging Face 修订号见 fetch.py。运行时额外生成 SHA-256 记录。代码依赖公开框架和预训练参数，使用了 AI 编程辅助。结果应由独立运行的日志核对，不能用快速测试替代。
