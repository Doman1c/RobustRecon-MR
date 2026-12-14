# RobustRecon-MR

**128 条 MRI 采样线，只留 44 条，还能拼回原图吗？**<br>
**What can we get back from just 44 of 128 MRI sampling lines?**

这里用 Python 玩一个小实验。先画一张「假脑袋」，让 8 个模拟线圈各看它一眼，再拿走一大半采样线。下面两种方法拿到的线索完全一样。

This little Python experiment starts with a head-shaped drawing called a *phantom*. Eight simulated coils each get a slightly different view. We drop most of the sampling lines and give both reconstructions exactly the same data.

![合成实验结果 · Synthetic phantom, zero-filled RSS, CG-SENSE, sampling mask and two error maps](docs/images/synthetic-sense.png)

先看上排中间那张，椭圆旁边多了几道影子。再看右边，用上线圈各自的灵敏度信息，影子淡了很多。下排两张误差图用同一把色尺，越亮表示偏差越大。

Look at the faint extra outlines in the top middle panel. Now look to the right. CG-SENSE uses what each coil can see to separate those overlapping shapes. The two error maps share a color scale, so brighter spots mean bigger misses.

**17.42% → 0.29%** 是这张无噪合成图的幅度误差（NRMSE）。这里生成数据和重建时用的是同一套已知的线圈灵敏度图，真实扫描可没这么省心。<br>
**17.42% → 0.29%** is the magnitude error (NRMSE) on this noise-free phantom. We know the exact coil maps because we made them. Real scans are trickier.

## 跑一遍 · Try it

在仓库根目录打开终端，进入 Python 3.12+ 的虚拟环境。CPU 能跑，不用下载 fastMRI，也不用训练模型。<br>
Open a terminal at the repo root with Python 3.12+ in a virtual environment. A CPU is plenty. No fastMRI download or model training needed.

```sh
python -m pip install -r requirements.txt
python -m experiment.wp1_synthetic
```

打开 `outputs/synthetic/sense.png` 看图，旁边的 `metrics.json` 记录了误差和迭代次数。想保留上一次的结果？在第二条命令后加 `--out outputs/another-run`。<br>
Open `outputs/synthetic/sense.png` for the picture and `metrics.json` next to it for the numbers. Add `--out outputs/another-run` to the second command to keep an earlier run.

<details>
<summary>Windows 上还没有虚拟环境？ · First time with PowerShell?</summary>

在新检出的仓库里运行下面三行即可。已有环境可以跳过。<br>
These three lines take you from a fresh checkout to the picture. Skip them if you already have an environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m experiment.wp1_synthetic
```

</details>

## 44 条是怎么算的？ · Why 44 lines?

![采样代码示意 · 32 periodic lines plus 16 center lines minus 4 shared lines gives 44](docs/images/pe-lines.png)

图里每一小格代表一条采样线。每 4 条取 1 条，先得到 32 条。中心 16 条（ACS）全部保留，其中 4 条已经选过了。算下来是 **32 + 16 − 4 = 44**，实际加速比约为 **2.91×**。<br>
Each little bar represents one sampling line. Taking every fourth line gives us 32. We also keep all 16 center lines (ACS). Four were already on the list, so we end up with **44 lines** and an effective acceleration of **128 / 44 ≈ 2.91×**.

## 看看代码 · Under the hood

下面这段可以直接在仓库根目录的 Python 里跑。重点看 `y`，两种方法都从它出发。<br>
Paste this into Python from the repo root. Keep an eye on `y`. Both methods start there.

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

- **`forward`** 模拟每个线圈会测到什么，只留下白线对应的测量。<br>
  Simulate each coil's measurements and keep the lines marked in white in the first figure.
- **`zf`** 把缺失的位置留成零，做逆变换，再把 8 张线圈图合成一张。<br>
  Leave the gaps at zero, run the inverse Fourier transform and combine the eight coil images.
- **`cg_sense`** 每轮都用当前的图像模拟一次采样，看看和手里的测量还差多少，再据此调整图像。<br>
  Simulate a scan of the current guess, compare it with the measurements we kept, and use the mismatch to update the image.

想改一行试试？把上面代码里的 `stride=4` 换成 `stride=2`，再看两种误差怎么变。<br>
Curious? Change `stride=4` to `stride=2` in the snippet and see what happens to both errors.

[完整示例 · Demo](experiment/wp1_synthetic.py) · [采样 · Sampling](simulation/sampling.py) · [FFT](simulation/fft.py) · [SENSE](simulation/sense.py)

<details>
<summary>数值检查与测试 · A few sanity checks</summary>

`x` 的形状为 `(H, W)`，`maps` 和 `y` 为 `(C, H, W)`。最后一轴为相位编码方向。FFT 只作用在最后两个轴，采用居中、正交归一化约定。CG 用前向算子和它的伴随求解 (AᴴA + λI)x = Aᴴy。<br>
`x` has shape `(H, W)`. The coil maps and `y` have shape `(C, H, W)`, with phase encoding last. The centered, orthonormal FFT acts on the last two axes. CG uses the forward operator and its adjoint to solve (AᴴA + λI)x = Aᴴy.

| 合成检查 · Synthetic check | 一次 CPU 实测 · Example CPU run |
|---|---:|
| FFT 往返 · FFT round trip | 4.13 × 10⁻¹⁶ |
| 复内积伴随 · Adjoint check | 3.07 × 10⁻¹⁵ |
| 全采样复数误差 · Fully sampled complex NRMSE | 4.25 × 10⁻¹⁶ |
| 欠采样 CG 迭代 · Undersampled CG iterations | 198 |
| 相对正规残差 · Relative normal-equation residual | 9.25 × 10⁻¹⁰ |

只测合成示例，运行下面两行。不同环境的浮点末位和迭代数可能略有差异。<br>
Run the synthetic tests below. The last few digits and iteration counts can vary across machines.

```sh
python -m pip install pytest
python -m pytest -q tests/test_phantom.py tests/test_sense.py tests/test_synthetic_demo.py
```

完整测试还会用到 SigPy 和内存里的 HDF5 样例，无需真实扫描。<br>
The full suite also uses SigPy and in-memory HDF5 fixtures. No scans required.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

</details>

## 真扫描上呢？ · What about real scans?

我们用 **8 个已查看的脑部 AXT2 开发卷**做过小规模检查，每卷只看一个中间层。两档加速用的是同一批卷。有时 CG 把有线圈覆盖的地方重建得更好，全图分数却更差。原因之一是线圈图在部分背景上为零，而带噪的参考图在那里仍有亮度。

We looked at **one middle slice from each of eight brain AXT2 development volumes**, using the same eight at both accelerations. One surprise was that CG could do better where its coil maps had coverage and still lose on the whole image. In parts of the background the maps force a zero output, while the noisy reference still has some brightness.

| 开发集观察 · Development only | 2× | 4× |
|---|---:|---:|
| 校准块从 24×24 缩到 16×16，NRMSE 变化中位数 · Median NRMSE change with a smaller calibration block | +0.359 pp | +0.298 pp |
| 看参考逐卷选优的平均 NMSE 相对降幅 · Relative drop in mean NMSE with reference-guided selection | 1.502% | 1.499% |

第一行的 pp 是百分点，正值表示误差增加，测量保持不变。第二行让每卷对照参考图在 7 个配置里选一个最好的，和每档用 8 卷选出的最佳固定配置比较。提升空间有限，我们就没再留出一部分测量来挑配置。<br>
In row one, pp means percentage points. Positive means higher error on the same measurements. In row two, we let the reference pick the best of seven settings for each volume and compared that with one setting tuned on all eight at each acceleration. That left little room for improvement, so we stopped before trying a held-out measurement selector.

**这些卷都已用于开发，不能再拿来做盲测。** 这里只分享开发观察，真实影像、真实重建图和本机清单都留在仓库外。<br>
**All eight volumes have been seen during development.** They cannot serve as a blind test set. Scans, real reconstructions and local manifests stay out of this repo.

<details>
<summary>数据来源与可选工具 · Data credit and optional tools</summary>

开发分析的数据来自 [NYU fastMRI](https://fastmri.med.nyu.edu/)。fastMRI 研究团队提供数据，未参与这里的分析或撰写。使用数据前请查看官方协议。<br>
The development analysis used data from the [NYU fastMRI Initiative](https://fastmri.med.nyu.edu/). Its investigators supplied the data and had no role in this analysis or write-up. Please check the data sharing agreement before using the dataset.

[Knoll et al., 2020](https://doi.org/10.1148/ryai.2020190007) · [Zbontar et al., 2018](https://arxiv.org/abs/1811.08839)

如果已有获准使用的多线圈 HDF5，可以先看 `python -m experiment.wp0_slice --help`。配对实验还依赖本地审计和前序记录。<br>
If you have authorized multi-coil HDF5 data, start with `python -m experiment.wp0_slice --help`. The paired experiments also need local audit records and earlier run outputs.

[单片审计 · Slice audit](experiment/wp0_slice.py) · [开发清单工具 · Cohort tools](experiment/wp0_dev.py) · [2×](experiment/wp2_pair.py) · [4×](experiment/wp2_r4.py) · [Crop](experiment/wp2_crop.py)

</details>

*研究与学习用途 · For research and learning only.*
