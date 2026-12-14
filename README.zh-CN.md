# RobustRecon-MR

[English](README.md) · **简体中文**

RobustRecon-MR 是一个多线圈 MRI 重建研究项目，主要考察采样方式和线圈校准对重建质量的影响。项目提供可在 CPU 上运行的 Python 示例，使用同一组欠采样 k 空间测量，比较零填充 RSS 与共轭梯度 SENSE（CG-SENSE）两种重建方法。

## 合成重建结果

示例在 128 × 128 的复数模体上模拟 8 个接收线圈。沿相位编码方向，从 128 条线中保留 44 条，实际加速比为 **2.91×**。

![合成模体、零填充 RSS、CG-SENSE、采样掩膜及绝对误差图](docs/images/synthetic-sense.png)

上排依次为参考幅度图和两种重建结果。下排为采样掩膜和两幅共用色标的绝对误差图。以幅度归一化均方根误差（NRMSE）衡量，**零填充 RSS 为 17.42%，CG-SENSE 为 0.29%**。

本例采用无噪声仿真，数据生成与重建使用同一组已知的线圈灵敏度图。这个结果用于验证受控条件下的算法实现。处理真实扫描时，灵敏度图的估计精度也会影响重建质量。

## 快速开始

建议使用 Python 3.12 或更高版本。在虚拟环境中进入仓库根目录，运行以下命令。合成示例仅依赖 NumPy、SciPy 和 Matplotlib，无需 fastMRI 数据、GPU 或训练权重。

```sh
python -m pip install -r requirements.txt
python -m experiment.wp1_synthetic
```

默认输出目录为 `outputs/synthetic/`，其中包含对照图 `sense.png` 和数值结果 `metrics.json`。如需保留上一次运行的结果，可在第二条命令末尾添加 `--out outputs/another-run`。

<details>
<summary>在 Windows 上使用 PowerShell 配置环境</summary>

首次克隆仓库后，可直接创建虚拟环境并运行示例，无需手动激活环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m experiment.wp1_synthetic
```

</details>

## 采样与重建

### 采样线数与实际加速比

[采样掩膜](simulation/sampling.py)由等间隔的相位编码（PE）线和连续采集的中心区域组成。每 4 条线取 1 条，共得到 32 条。中心 16 条自校准（ACS）线中，有 4 条已经包含在等间隔采样中。因此，去重后实际保留 **32 + 16 − 4 = 44** 条线。

![等间隔 PE 线、中心 16 条 ACS 线及其并集，包含 4 条重叠线](docs/images/pe-lines.png)

本例中的 ACS 线参与重建。线圈灵敏度图由仿真直接提供，无需从 ACS 估计。

### 两种方法如何使用同一组测量

下面的代码可在仓库根目录直接运行。两种方法共用复数测量 `y` 和参考幅度图。[完整示例](experiment/wp1_synthetic.py)还包含数值检查与绘图步骤。

```python
import numpy as np
from simulation.complex_signal import apply_linear_phase
from simulation.fft import ifft2c
from simulation.phantom import multi_tissue_phantom
from simulation.sampling import pe_mask
from simulation.sense import cg_sense, coil_maps, forward, rss

x = apply_linear_phase(multi_tissue_phantom(128))
maps = coil_maps(x.shape, ncoils=8)
mask = pe_mask(128, stride=4, acs=16)
y = forward(x, maps, mask)

zf = rss(ifft2c(y))
estimate, stats = cg_sense(y, maps, mask, lam=1e-4)
recon = rss(maps * estimate)

truth = np.abs(x)
for name, image in [("Zero-filled RSS", zf), ("CG-SENSE", recon)]:
    error = np.linalg.norm(image - truth) / np.linalg.norm(truth)
    print(f"{name}  {error:.2%}")
```

- **[前向模型](simulation/sense.py)** 将图像分别乘以各线圈的灵敏度图，做[中心化傅里叶变换](simulation/fft.py)，再按掩膜保留已采样的线。
- **零填充 RSS** 将未采样位置保留为零，逆变换得到各线圈图像，再将各线圈的幅度平方相加并取平方根（RSS），得到合成幅度图。
- **CG-SENSE** 通过前向算子和伴随算子迭代估计一张复数图像。`lam` 控制 L2 正则化强度。评价时，先用灵敏度图将估计结果映射回各线圈，再做 RSS 合成。

幅度 NRMSE 为重建幅度与参考幅度之差的 L2 范数除以参考幅度的 L2 范数。两种方法均不单独调整亮度或拟合增益。

<details>
<summary>数组约定与数值检查</summary>

图像 `x` 的形状为 `(H, W)`，线圈灵敏度图和测量的形状为 `(C, H, W)`。首轴为线圈，最后一轴为 PE。布尔掩膜 `(W,)` 沿线圈和读出方向广播。FFT 仅作用于最后两个轴，采用中心化、正交归一化约定。

CG 通过算子求解 (AᴴA + λI)x = Aᴴy，无需显式构造编码矩阵。欠采样示例采用 λ = 10⁻⁴、相对容差 10⁻⁹，最多迭代 300 次。求解结束后独立复算正规方程的相对残差。

| 数值检查 | 一次 CPU 实测结果 |
|---|---:|
| FFT 往返相对误差 | 4.13 × 10⁻¹⁶ |
| 复内积伴随相对误差 | 3.07 × 10⁻¹⁵ |
| 32 × 32 全采样复数 NRMSE | 4.25 × 10⁻¹⁶ |
| 欠采样 CG 迭代次数 | 198 |
| 最终正规方程相对残差 | 9.25 × 10⁻¹⁰ |

不同运行环境下，浮点结果的末位和迭代次数可能略有差异。

</details>

## fastMRI 开发集结果

### 已查看的开发集 · 8 卷

本次分析使用 **8 个已查看的脑部轴位 T2 加权开发卷**，每卷取一个中间层。两档加速使用同一批切片，采样预算均包含 24 条中心 PE 线。各方法采用相同的中心裁剪，在原始幅度尺度下与文件中的 RSS 参考图比较。

| 开发集比较 | 2× | 4× |
|---|---:|---:|
| 校准块从 24 × 24 缩至 16 × 16，逐卷 NRMSE 变化的中位数 | +0.359 个百分点 | +0.298 个百分点 |
| 根据参考逐卷选优后，平均 NMSE 的相对降幅 | 1.502% | 1.499% |

**校准块大小**　保持重建测量不变，只缩小 ESPIRiT 估计线圈灵敏度图时能使用的中心区域。正值表示缩小校准块后误差增加。逐卷计算 4× 与 2× 的变化之差，中位数为 −0.069 个百分点。

**选择收益上界**　根据参考图在 7 个 CG 配置中逐卷选优，再与该加速档下全部 8 卷共用的最优固定配置比较。NMSE 为 NRMSE 的平方。平均 NMSE 的相对降幅有限，未达到继续开展测量留出选择实验的预设条件。

### 同批次未见卷 pilot · 10 卷

在同一 fastMRI 批次中，按归档顺序排除已查看的卷、重复数据和能核实的关联检查。评分前锁定 10 个合格的新卷，每卷取一个中间层。**10/10 卷在共同支持内的误差下降，4/10 卷在全图上排名反转，其中 3 卷的固定支持下界已经超过原始零填充误差。** 全部 10 卷均可评价。

| 固定 2× 对照，每卷一个中间层 | 开发集（已查看） | 同批次 pilot（评分前未见） |
|---|---:|---:|
| 共同支持内 CG-SENSE 的 NRMSE 更低 | 8/8 | 10/10 |
| 支持内 CG-SENSE 更低，全裁剪区却更高 | 3/8 | 4/10 |
| 上述反转中，下界严格超过零填充全图 NRMSE | 2/3 | 3/4 |

两批对照均固定为精确 2×，总预算含 24 条中心线。CG-SENSE 只用中心 24 × 24 块做单组 ESPIRiT 校准，特征值截断阈值 0.95，λ = 0.01。两法使用相同的复数测量、裁剪和未缩放的 RSS 参考。共同支持指灵敏度图非零的像素。pilot 中 CG-SENSE 相对零填充的 NRMSE 逐卷变化中位数为支持内 −8.293 个百分点、全图 −2.297 个百分点。

模型输出 RSS(Sx) 在支持外恒为零，因此全图 NRMSE 至少等于**支持外参考能量占比的平方根**。对其中 3 个反转卷，即使支持内完全正确，固定支持下的输出仍无法超过零填充。另 1 卷的下界不足以单独解释反转。支持外可能包含低信号组织和噪声，不能据此判断组织损失。

**结论范围**　两批分别报告，不合并为独立受试者样本。pilot 是同批次、单层的卷级复核，尚未验证跨域或受试者独立性。两批卷均已查看，后续不再作为未见终测集。

### 两项独立的实现检查

- **合成线圈失配**　在同一无噪声模体和同一组测量下，只改变反演时使用的灵敏度图。准确图、平滑的相对幅相扰动、沿 PE 错位 1 像素的全图 NRMSE 分别为 0.290%、1.637%、0.816%。这些是人工扰动，不能用来估计真实运动的影响。
- **Wavelet-SENSE**　在两个已查看的开发卷上，与开发集固定 CG 配置（2×，24 × 24，截断阈值 0.90）共用测量和灵敏度图。全图 NRMSE 分别从 7.02% 变为 6.87%、从 17.82% 变为 17.81%。两次求解均收敛，耗时均更长。这里只检查运行与数值表现，未在 10 卷 pilot 中评测小波方法。

## 运行测试

安装合成示例依赖后，可用以下命令运行合成测试。

```sh
python -m pip install pytest
python -m pytest -q tests/test_phantom.py tests/test_sense.py tests/test_synthetic_demo.py
```

完整测试还会使用 SigPy 和内存中的 HDF5 样例，无需真实扫描数据。

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## 数据来源与使用说明

开发分析的数据由 [NYU fastMRI](https://fastmri.med.nyu.edu/) 研究团队提供。该团队未参与本项目的分析或报告撰写。使用数据前请查阅官方数据共享协议。

- [Knoll 等，2020](https://doi.org/10.1148/ryai.2020190007)
- [Zbontar 等，2018](https://arxiv.org/abs/1811.08839)

如已获得多线圈 HDF5 数据的使用授权，可在安装开发依赖后运行 `python -m experiment.wp0_slice --help`。配对实验还需要本地审计记录和前序实验输出。请将原始测量、真实重建结果及本地清单保存在仓库外。

[单片审计](experiment/wp0_slice.py) · [开发清单](experiment/wp0_dev.py) · [2× 对照](experiment/wp2_pair.py) · [4× 对照](experiment/wp2_r4.py) · [灵敏度图支持范围分析](experiment/wp2_crop.py)

*仅供研究与教学使用。*
