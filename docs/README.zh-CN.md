# TinyTraj-IL

[English](../README.md) · [PiPER 数据格式与评测](../examples/piper/README.md)

面向固定机位、动作节奏相近的桌面操作。输入一组有固定顺序的二维关键点，输出整段关节或末端动作。核心只依赖 NumPy。视觉检测器可以单独替换，腕摄反馈可以按需接入。

## 快速体验

在仓库根目录使用 Python 3.10 及以上版本运行

```bash
python -m pip install .
tinytraj demo artifacts/demo
```

示例生成 64 条合成抓放示范，用一个未参与拟合的新摆位预测 81 帧动作。四列分别是末端 XYZ 和夹爪开度。输出误差只衡量对合成函数的拟合程度，不能解释为真机精度。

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

## 学习与反馈

每个关键点的横纵坐标标准化后展开成九个多项式特征。岭回归学习动作与位置的关系，按训练集留一误差融合整组和单点预测，再用截断 SVD 压缩权重。学习期间各通道共享融合权重，混用毫米、弧度等单位前要考虑尺度。相机、抓取方向或运动节奏变化较大时需要重新验证。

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
