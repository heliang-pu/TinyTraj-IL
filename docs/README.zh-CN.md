# TinyTraj-IL

[English](../README.md) · [PiPER 实验与数据格式](../examples/piper/README.md) · [自动化测试](https://github.com/heliang-pu/TinyTraj-IL/actions/workflows/test.yml)

**把物体往右挪，放置点保持不动。机械臂的轨迹应该跟着变哪一段？**

TinyTraj-IL 从示范里学习二维图像关键点与整段动作之间的关系。只要给出新摆位的关键点，模型就能一次预测从接近、抓取到放下的动作。核心只依赖 NumPy，在 CPU 上就能训练和推理，无需预训练权重。

下面的合成示例把抓取点向右移了 80 像素。抓取时，夹爪预测的 X 坐标随之移动约 **52 毫米**。放置时，两条轨迹的 X 坐标都约为 **122.84 毫米**。

![合成抓放示例。蓝线和橙线在抓取阶段分开，在放置阶段重新重合。](assets/pick-shift.svg)

## 超出训练位置范围后，四种方法表现如何？

在相同的 Isaac Sim 摆位上，TinyTraj-IL 套杯成功 **12/13**，金字塔叠杯成功 **13/13**。扶瓶时，使用相同的夹爪补偿，Phoenix 和 Roll-JEPA 都扶起了全部 8 个远处的瓶子，TinyTraj-IL 扶起了 6 个。

| 任务 | TinyTraj-IL | Phoenix | DINO-JEPA | Roll-JEPA |
| --- | ---: | ---: | ---: | ---: |
| 套杯 | **92.3%（12/13）** | 76.9%（10/13） | 23.1%（3/13） | 0%（0/13） |
| 金字塔叠杯 | **100%（13/13）** | 84.6%（11/13） | 0%（0/13） | 0%（0/13） |
| 扶瓶（夹爪补偿） | 75%（6/8） | **100%（8/8）** | 87.5%（7/8） | **100%（8/8）** |

**怎样判断位置超出了训练范围？** 评测结束后，我们按任务把 TinyTraj-IL 训练示范中物体中心的初始桌面坐标画出来，用能包住这些点的最小凸多边形划定范围。叠杯时将三个杯子的位置合并统计。只要有一个物体中心落在范围外，就纳入上表。两项叠杯任务共用的 20 组新摆位中有 13 组符合条件，扶瓶的 15 组中有 8 组符合条件。四种方法使用同一批筛选结果。

**怎样算成功？** 叠杯要求最后一秒夹爪已松开，杯子持续满足堆叠条件。扶瓶要求瓶子被提起、释放并保持直立。表中扶瓶使用仿真控制器补偿，每指最多额外闭合 9.5 毫米。关闭补偿后，四种方法在这 8 局均为 **0/8**。另有 7 局斜放的瓶子中心落在训练范围内，未计入上表。即使加了补偿，TinyTraj-IL 在这 7 局也只成功 **2 局**。

这是评测后按位置筛出的子集，样本较少。各方法使用的相机、训练预算和重规划周期不同。[完整 PiPER 实验](../examples/piper/README.md#reference-experiment)列出了 TinyTraj-IL 全部 140 局的成绩。真机和双臂协同效果尚未验证。

## 从三个杯口到 209 步动作

PiPER 版本用 295 条仿真示范训练，其中套杯 80 条、金字塔叠杯 80 条、扶瓶 135 条。五组轨迹预测参数和纠偏参数共约 **298 KiB**。下面以右臂叠杯为例。

**1. 从图像里找到杯子。** [视觉模块](../src/tinytraj/piper/vision.py)用 OpenCV 在高位顶摄首帧中拟合三个杯沿的椭圆，按画面纵坐标排列圆心，得到六个像素坐标。检测到的杯口数量不等于三个时，保持初始姿态。

**2. 学习抓取和放置分别受哪个点影响。** [岭回归](../src/tinytraj/model.py)把每个杯口的坐标展开成九个多项式特征，分别用全部杯口和单个杯口拟合时间对齐的示范。训练时逐条留出示范，估算每个模型在各个时刻的预测误差。误差越小，权重越高。这样，伸手时可以更多参考待抓杯，放下时可以更多参考底杯。

**3. 压缩动作规律。** 截断奇异值分解（SVD）把回归权重拆成两个小矩阵。叠杯保留 16 个主要变化方向。换个摆位后，模型根据新的像素特征重新组合这些方向，一次得到 209 步动作，每步包含六个关节目标和一个夹爪开度。


式中，$x$ 是六个像素坐标，$\phi(x)$ 是展开后的特征，$W_1$ 和 $W_2$ 是分解得到的两个矩阵，$b$ 是从示范学到的偏置。

$$
\hat A = \operatorname{reshape}_{209\times 7}\left(\phi(x) W_1 W_2 + b\right)
$$

**4. 抓取前用腕摄纠偏。** 在第 16 和 112 步，[腕摄纠偏模块](../src/tinytraj/servo.py)根据画面中的水平偏差、学到的斜率和第一关节的当前角度，估算修正目标。把它与六步后的计划角度相减，修正量限制在 ±0.006 弧度内，放置前逐渐减到零。策略每次输出 8 步动作，只在指定时刻做局部纠偏。

生成专家示范时使用了仿真物体位姿。[策略推理](../src/tinytraj/piper/policy.py)只读取任务名、RGB 图像和机械臂关节反馈。用这些输入离线回放，3,240 个动作块都在数值容差内复现。仓库包含适配器和回放检查脚本，原始权重、示范和 Isaac 场景未随仓库发布。

## 用两个点跑一次抓放

在 Python 3.10 或更新版本的虚拟环境中执行以下命令，无需下载数据集。

```bash
git clone https://github.com/heliang-pu/TinyTraj-IL.git
cd TinyTraj-IL
python -m pip install .
tinytraj demo artifacts/demo
```

示例生成 64 条合成示范，拟合模型，再预测一个训练时没见过的摆位。在同一目录运行下面的代码，就能比较图中两条轨迹的抓取点与放置点。

```python
from tinytraj import TrajectoryModel

model = TrajectoryModel.load("artifacts/demo/model.npz")
for pick_x in (154, 234):
    path = model.predict([[pick_x, 286], [509, 156]])  # 抓取点、放置点
    print(path.shape, path[[20, 60], 0].round(2))     # 第 20 和 60 步的 X 坐标
```

每条轨迹有 81 步，四列依次是 X、Y、Z 和夹爪开度。[示范生成函数](../src/tinytraj/demo.py)设定每像素对应 0.65 毫米。示例输出的误差只衡量对该函数的拟合程度，无法据此推算真机定位精度。

## 换成自己的机器人

| 步骤 | 需要提供的数据 |
| --- | --- |
| 视觉 | 每条示范起始画面的 K 个关键点，按同一物体角色和机位顺序排列 |
| 动作 | 每条示范 T 步，每步 D 个控制目标，抓取、抬升、释放等阶段尽量对齐 |
| 训练 | 把形状为 (N,K,2) 的 points 和 (N,T,D) 的 actions 存入一个 NPZ |
| 预测 | 提供形状为 (K,2) 的新关键点，得到 (T,D) 的轨迹 |

```bash
tinytraj fit artifacts/demo/train.npz artifacts/demo/model.npz --rank 8 --alpha 0.008
tinytraj predict artifacts/demo/model.npz artifacts/demo/points.npy artifacts/demo/predicted.npy
```

双臂可把左右各七维目标按固定顺序拼成 14 维。四路相机可各自贡献关键点，训练和部署要使用相同的时间同步方式、分辨率和关键点顺序。目前做过 14 维数组测试，原 PiPER 实验只验证了右臂和两路画面。要学双臂协作还需要双臂都在操作的示范。

学习期间各通道共享融合权重，混用毫米、弧度等单位前要考虑尺度。相机、抓取方向或运动节奏变化较大时需要重新验证。

腕部纠偏示例中，先用像素和关节增量样本标定斜率，使用对准时的像素中位数作为中心。每个抓取窗口计算一次偏移，后续动作块沿用该偏移，接近窗口末端逐渐衰减。

```python
import numpy as np
from tinytraj import WristCorrection

servo = WristCorrection.fit(
    pixels=[80, 100, 120], deltas=[0.04, 0, -0.04],
    aligned_pixels=[99, 100, 101], limit=0.03, channel=0,
)
plan = np.zeros((40, 7))
offset = servo.offset(pixel=108, measured=np.zeros(7), planned=plan[6])
chunk = servo.apply(plan[:8], offset, step=0, start=0, end=24)
```

## 工程入口

- [拟合与推理](../src/tinytraj/model.py)负责特征、岭回归、低秩分解和存取模型。
- [纠偏模块](../src/tinytraj/servo.py)负责选择关节、限幅和时间窗口。
- [PiPER 适配器](../src/tinytraj/piper/)负责杯沿、瓶底识别和任务分支。需要安装 `python -m pip install ".[vision]"`。
- [测试](../tests/)覆盖短轨迹、14 维输出、黑屏、无效输入和模型读写。

模型仅返回数组。部署前要另行验证工作空间、关节范围、速度、碰撞和感知失效处理。请在不同场景间拆分训练与测试数据，单独统计新位置、新方向、新外观和遮挡下的成功率。
