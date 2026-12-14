# RobustRecon-MR

CPU-first experiments for multi-coil MRI reconstruction, with a self-contained complex phantom and matrix-free CG-SENSE.

这个开发版用一个可核验的小实验，演示如何从多线圈欠采样测量恢复复数图像。可以跟着代码检查采样、正反变换、复数伴随和迭代收敛。**合成示例只需 NumPy、SciPy 和 Matplotlib，无需 fastMRI、SigPy、GPU 或训练权重。**

## 快速开始

从仓库根目录运行。建议 Python 3.12 或更新版本。已有环境可以直接使用。以下 PowerShell 示例在新检出的仓库中创建环境。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
& $py -m experiment.wp1_synthetic
```

在已安装依赖的环境中，复跑只需一条命令，适用于 Windows、Linux 和 macOS。

```sh
python -m experiment.wp1_synthetic --out outputs/synthetic
```

- `sense.png` 并排显示 phantom 幅度、零填充 RSS、CG-SENSE RSS、PE 采样掩膜和两幅绝对误差图。幅度显示范围为 0–1，误差图共用 0–0.5。评分直接使用原始数组。
- `metrics.json` 保存 FFT、伴随、全采样恢复、采样预算、CG 迭代和误差。命令行也会打印这些指标。默认目录为 `outputs/synthetic`，再次运行会更新同名文件。用 `--out` 指定新目录可保留多个版本。

### 应该看到什么

默认实验在相同的无噪测量上比较两种方法。下表是一次 CPU 运行的结果，浮点末位和迭代数可因库版本而异。

| 检查 | 实测值 |
|---|---:|
| FFT 往返相对 L2 误差 | 4.13 × 10⁻¹⁶ |
| 复数伴随内积相对误差 | 3.07 × 10⁻¹⁵ |
| 32×32 全采样复数 NRMSE，λ = 0 | 4.25 × 10⁻¹⁶，1 步 |
| 128×128 零填充幅度 NRMSE | 17.4173% |
| 128×128 CG-SENSE 幅度 NRMSE | 0.2897% |
| 欠采样 CG 停止情况 | 198 步，正规方程相对残差 9.25 × 10⁻¹⁰ |

**0.2897% 只属于合成实验。** 数据生成和重建共享已知、平滑且逐像素归一化的线圈灵敏度图。这个例子用于检查实现，不能据此预测真实扫描的表现。

## 从测量到重建

| 数组 | 形状 | 约定 |
|---|---|---|
| 复图像 `x` | `(H, W)` | 行为读出方向 RO，列为相位编码方向 PE |
| 灵敏度图 `maps` 和测量 `y` | `(C, H, W)` | 线圈轴为 0，PE 轴为 −1 |
| `mask` | `(W,)` | 布尔向量，沿线圈和 RO 广播，一列是一条 PE 线 |

1. [合成入口](experiment/wp1_synthetic.py) 给[多区域 phantom](simulation/phantom.py) 加入[非零相位](simulation/complex_signal.py)，再生成 8 个满足 Σ_c |S_c|² = 1 的复线圈场。
2. [中心化 FFT](simulation/fft.py) 仅在最后两轴执行 `ifftshift → fft2 → fftshift`，采用 `norm="ortho"`。因此逆 FFT 也是 FFT 的伴随。
3. [PE 线采样](simulation/sampling.py) 取步长 4 的周期线与中心 16 条 ACS 的并集。128 列中实际保留 32 + 16 − 4 = 44 条，含中心区间 [56, 72)，有效 R = 128/44 ≈ 2.91。这里的 ACS 只参与采样，合成示例不从 ACS 估计 maps。
4. [SENSE 算子](simulation/sense.py) 的 forward 计算 Ax = M F(Sx)。adjoint 对测量应用相同掩膜，逆 FFT 后乘各线圈场的复共轭并求和。欠采样下 AᴴA 通常不等于单位阵。
5. CG-SENSE 只调用这对算子求解 (AᴴA + λI)x = Aᴴy。示例用 λ = 10⁻⁴、相对容差 10⁻⁹ 和最多 300 步。完成后独立复算 ‖(AᴴA + λI)x − Aᴴy‖₂ / ‖Aᴴy‖₂。

RSS 为沿线圈轴的平方模求和再开方。零填充取 RSS(Fᴴy)，CG 取 RSS(Sx̂)，共同对照 |x|。NRMSE 为误差的 L2 范数除以参考的 L2 范数。合成入口另报复数解的 NRMSE，复数伴随测试使用独立的复随机测量与共轭内积。

## 验证

示例本身包含数值断言。FFT、伴随和全采样恢复的相对误差需小于 10⁻¹⁰，欠采样正规方程相对残差需小于 10⁻⁸。只运行合成测试时，先在当前示例环境中安装 pytest。

```sh
python -m pip install pytest
python -m pytest -q tests/test_phantom.py tests/test_sense.py tests/test_synthetic_demo.py
```

完整的公开测试和可选真实数据工具还需要 h5py、Pillow 和 SigPy。测试用合成数组及内存中的 HDF5 样例，无需真实文件。

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

验证环境为 Python 3.14.7、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2、pytest 9.2.0。完整测试另用 h5py 3.16.0、Pillow 13.0.0 和 SigPy 0.1.27。依赖文件给出安装约束，未逐一测试所有版本组合。

## 真实数据工具与开发观察

[单片审计](experiment/wp0_slice.py) 读取用户自行取得授权的多线圈 HDF5，检查编码头、PE 支持、存储 mask 和同层 RSS 的中心裁剪。输入 `kspace` 的形状为 `(N, C, H, W)`，默认读取中间层。用 `python -m experiment.wp0_slice --help` 查看参数。数据、缓存和输出必须留在仓库外的本地目录。

[开发清单](experiment/wp0_dev.py) 和 [R=2](experiment/wp2_pair.py)、[R=4](experiment/wp2_r4.py)、[crop 对照](experiment/wp2_crop.py) 是研究流程代码，依赖对应的本地输入及前序记录。公开版不提供真实数据、图像、卷标识映射、测量索引或逐卷运行缓存。真实实验不能仅凭本仓库重建原始队列。

**以下仅为 8 个已查看的 fastMRI 脑部 AXT2 开发卷的描述性分析，每卷 1 个中间层。** 两档使用同一批卷，每档均保留 24 条中心线。这里的完整 Ω 指该档的全部已采测量。主指标比较未单独缩放的中心裁剪幅度与文件 RSS，参考含噪并与输入共享测量。

| 开发分析 | 精确 2× | 精确 4× |
|---|---:|---:|
| 有效配对 | 8/8 | 8/8 |
| 16×16 减 24×24 校准块的 NRMSE 变化中位数 | +0.359 个百分点 | +0.298 个百分点 |
| 参考逐卷选优相对该档全部 8 卷调出的最强固定法，平均 NMSE 相对降幅 | 1.502% | 1.499% |

校准块比较固定 crop = 0.95、λ = 0.01 和测量，只缩小估计 maps 时使用的中心方块。逐卷计算两档变化之差，中位数为 −0.069 个百分点。参考逐卷选优（oracle）使用本地封存的 7 个 CG 配置，衡量候选库的上界。24×24 下取 crop 为 0.95 或 0.90，分别配 λ 为 0.003、0.01、0.03，另含 16×16、crop 0.95、λ 0.01。两档的全组最强固定法均为 24×24、crop 0.90、λ 0.01，仅作开发对照。NMSE 为 NRMSE 的平方，相对降幅按两种方法的平均 NMSE 计算。两档均未通过预设的留出选择条件，未开展 H 留出。

部分卷在 maps 非零区的误差下降，但零支持区产生的误差足以使全图排名反转。单次扰动观察也无法估计扫描噪声。上述探索不能证明患者独立性或盲测性能。后续独立验证需要预先固定协议和另行取得授权的未查看数据。仅供研究与教学使用。
