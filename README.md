# 图像分析与机器学习 · 四组视觉实验

本仓库提供分类、表征学习、目标检测、人体分割与姿态估计的实验代码。数据、训练权重和临时运行文件保存在仓库外。浮点运算和 GPU 调度可能使不同机器的结果略有差别。

[报告与代码下载](https://github.com/MOREMAAAN/iaml-vision-experiments/releases/tag/v1.2.0) · [训练时长对照表](comparison.csv)

## 阅读指南

[27 页报告 PDF](https://github.com/MOREMAAAN/iaml-vision-experiments/releases/download/v1.2.0/2450627_MoHanxi_IAML_Report.pdf) · [补充复核记录](validation_records.json)

- 第 5 页区分同一模型受扰动后的降幅与两模型在同一输入上的精度差。表 1.3 对同一图像的四项预测成组重抽样。
- 第 9、12 页区分预训练方案、温度和训练时长。表 2.4 的增量先按种子配对计算，再四舍五入至两位。
- 第 16–18 页分别检查重叠漏检、误分类、定位偏差和背景误检，再分析网球场景微调的影响。
- 第 24 页把同一验证集按关键点标注完整度分组。第 25 页区分独立 35 轮训练和 210 轮训练经过第 35 轮时的状态。

## 主要结果

在固定数据划分下，用 3 个随机种子分别完成 11 种配置的短训和长训，共 66 次、5,232 轮。下表展示相同种子配对后，长训终点与独立短训的平均差值。均值和变化量分别保留两位小数。

| 模型与指标 | 轮数 | 短训均值 | 长训均值 | 变化（百分点） | 报告页 |
|---|---:|---:|---:|---:|---:|
| DeiT-Tiny，20% 训练图，从头训练 Top-1 | 12 → 96 | 38.38% | 49.63% | +11.25 | 7 |
| SimCLR，温度 0.5，每类 10 张线性探测 | 20 → 160 | 41.73% | 49.56% | +7.83 | 12 |
| SegFormer，边界 F1 | 22 → 132 | 41.15% | 51.21% | +10.06 | 25 |
| 翻转热图，PCK@0.05 | 35 → 210 | 44.53% | 38.69% | −5.83 | 25 |

第三题保留 6 轮网球场景微调。第 17–18 页逐类分析了 AP75 变化，附 5,000 次按图配对重抽样。只有一个标注的汽车类在微调前后跨过 IoU 阈值，单独拉低九类平均 AP75 达 11.11 个百分点。

## 在 CPU 上复核统计

在源码目录用 Python 3.10 或更高版本运行 `python review.py`。此命令仅使用标准库，核对训练时的 14 个源文件、66 条训练记录与各次的轮数，再从 `training_records.json` 重新计算并逐列比对 `comparison.csv` 的 50 行指标。安装 NumPy 和 Matplotlib 后，运行 `python review.py --figures review_plots` 可重绘图 1.3、2.4 和 4.5。

这一步核对已记录的数值和统计过程。复跑模型、验证权重与数据划分请按下文操作。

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
4. COCO 中恰好一人、非 crowd、有掩码、标注关键点至少 8 个且面积比例至少 5%。掩码与关节共享图像 ID。分割使用整图，姿态使用向外扩 10% 的真值框，PCK 距离在归一化正方形中计算。边界匹配用 2 像素切比雪夫半径。 [SAM](https://huggingface.co/facebook/sam-vit-base) 点提示从真值掩码距离变换选取，框来自检测器，漏检按空掩码计。点提示反映模拟交互条件，框计时含检测，三种提示均重新编码。

## 附加分析

执行第一题后运行 `python paired.py`，对 3,925 张验证图像按图配对重抽样 5,000 次，计算准确率差的 95% 区间和双侧精确 McNemar 检验，并从模型正确性组合中选取不同类别图像。执行第二题后运行 `python centers.py`，轮流将十个类别作为正常类，比较相同中心距离评分下的 AUROC 及类内外余弦相似度。执行第四题后运行 `python occlusion.py`，对比 COCO 可见性标记 v=1 与 v=2 的 PCK。汇总图可用 `python plots.py` 生成。

执行第三题后运行 `python tennis_audit.py`，在 CPU 上用原始权重和微调权重复算 40 张留出图的逐类 AP、AP75，保存汽车案例，并对网球拍和人物做 5,000 次按图配对重抽样，种子为 20261231。输出 tennis_audit.json、tennis_car.png、tennis_bootstrap.png 和对应的 npz 文件。每次重抽样共用图像索引，保留一张图内所有目标。

### 补充复核

在主实验和 python paired.py 完成后，执行 python validation.py。程序只使用 CPU，复用本地已下载的检测器、主实验的 6 个分割和姿态模型以及已有分类预测。需要原始 COCO 标注与验证图片，输出如下。

| 文件 | 对应内容 |
|---|---|
| robustness.json | 表 1.3，3,925 张图上两模型的净正确数损失及配对差区间 |
| scene_check.json、case_detail.png | 表 3.5、图 3.3，图 139、776、441247 的逐图匹配和局部示例 |
| full_labels.json | 表 4.5–4.6，完整与部分标注组的分割和姿态评测，及完整组的配对差区间 |

分类和姿态均用种子 20261231 作 5,000 次按图配对重抽样。姿态评测保留同一人的全部关节。17 点完整指每点 v>0，v=1 表示已标注但不可见。训练样本筛选条件仍为至少 8 个有效点。诊断记录中每条 examples 按错误类型、预测类别、置信度、对应标注类别、IoU 排列。复核没有改动训练和主评测代码。

仓库的 validation_records.json 合并上述三份数值输出，供 review.py 离线核对净损失、检测计数与关节分组。离线复核不重新执行神经网络推理。重跑时机器与库版本可能影响浮点结果。

## 训练时长对照

在基础实验准备好数据后，运行以下命令。第一行测试安装和输入格式，第二行按预先设定的顺序训练 66 次，第三行逐一核验训练记录、权重校验值及数据划分，并生成 `comparison.csv`。第四行从三组完整记录生成曲线及样本标准差阴影。如未运行基础实验，可省略第三行的 `--base ../results`。如果自定义了基础实验输出目录，请把该路径改为实际目录。

```bash
python longrun.py --smoke
python longrun.py
python compare.py --weights --base ../results
python duration_figures.py
```

| 选择的模型 | 短训 | 长训中点 | 长训终点 |
|---|---:|---:|---:|
| ResNet-18 和 DeiT-Tiny 从头训练，20% 和全量 | 12 | 48 | 96 |
| SimCLR，温度 0.2 和 0.5 | 20 | 80 | 160 |
| 每类 500 张的监督分类 | 35 | 105 | 210 |
| U-Net 空洞率 1 和 2、SegFormer | 22 | 66 | 132 |
| 带左右对换翻转的关键点热图 | 35 | 105 | 210 |

数据划分和测试扰动固定使用 20261231。在 20261231、20270101 和 20270102 三次重复中，每次使用同一个训练种子控制模型初始化、批次顺序和训练增强。每个种子下，短训和长训从相同初始化开始，按各自总轮数执行完整余弦退火。中点是长训途中的一次评测，学习率尚未退火到零。报告全部固定评测点，不根据测试集峰值挑选轮次。三个种子的标准差用样本标准差，差值按同种子配对计算，增量以百分点表示。

默认结果在数据目录同级的 `duration/`，可用 `IAML_STUDY` 指定空目录。用 `--groups 1`、`--groups 2` 或 `--groups 4` 仅运行相应题目。再次运行会跳过已有完整记录的组合，中断的单次训练从头开始。调试输出在 `duration_check/check/`，正式汇总程序会拒绝调试记录。权重保留在本地，提交时不打包。

## 来源和复核

全部下载地址及 Hugging Face 修订号见 fetch.py。运行时额外生成 SHA-256 记录。代码依赖公开框架和预训练参数，使用了 AI 编程辅助。结果应由独立运行的日志核对，不能用快速测试替代。
