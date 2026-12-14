# RobustRecon-MR

**English** · [简体中文](README.zh-CN.md)

RobustRecon-MR is a Python project for studying how sampling and coil calibration affect multi-coil MRI reconstruction. The CPU demo compares zero-filled root-sum-of-squares (RSS) and conjugate-gradient SENSE (CG-SENSE) using the same undersampled k-space measurements.

## Synthetic reconstruction

The demo simulates eight coils on a 128 × 128 complex phantom. It retains 44 of 128 phase-encoding lines, for an effective acceleration of **2.91×**.

![Synthetic phantom, zero-filled RSS, CG-SENSE, sampling mask and absolute error maps](docs/images/synthetic-sense.png)

The top row shows the reference magnitude and the two reconstructions. The lower row shows the sampling mask and absolute errors on a common color scale. Magnitude NRMSE was **17.42% for zero-filled RSS** and **0.29% for CG-SENSE**.

This is a noise-free simulation. The forward model and reconstruction share the same known coil sensitivity maps. The result checks the implementation under controlled conditions. Performance on acquired data also depends on how accurately those maps can be estimated.

## Quick start

Use Python 3.12 or later in a virtual environment. Run the following commands from the repository root. The demo needs only NumPy, SciPy and Matplotlib. It runs on a CPU without fastMRI data or trained weights.

```sh
python -m pip install -r requirements.txt
python -m experiment.wp1_synthetic
```

The default output directory is `outputs/synthetic/`. It contains the comparison figure (`sense.png`) and numerical results (`metrics.json`). Use `--out outputs/another-run` to preserve a previous run.

<details>
<summary>Windows setup with PowerShell</summary>

For a fresh checkout, these commands create a virtual environment and run the demo without activating it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m experiment.wp1_synthetic
```

</details>

## Sampling and reconstruction

### Counting acquired lines

The [sampling mask](simulation/sampling.py) combines regularly spaced phase-encoding (PE) lines with a fully sampled central region. A stride of four selects 32 lines. Four of the 16 central autocalibration signal (ACS) lines are already in that set. The total is **32 + 16 − 4 = 44** unique lines.

![Periodic PE lines, the 16 central ACS lines and their union, with four overlapping lines](docs/images/pe-lines.png)

In this example, the ACS lines contribute to the measurements. The simulation supplies the coil maps directly.

### Comparing the two methods

The following example uses the same measurements `y` and the same reference magnitude for both methods. The [full demo](experiment/wp1_synthetic.py) adds numerical checks and generates the figure.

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

- **[Forward model](simulation/sense.py)** — For each coil, `forward` multiplies the image by its sensitivity map, applies a [centered Fourier transform](simulation/fft.py) and retains the sampled lines.
- **Zero-filled RSS** — Missing samples remain zero. An inverse Fourier transform produces one image per coil. RSS combines them by taking the square root of the sum of squared magnitudes.
- **CG-SENSE** — The solver uses the forward operator and its adjoint to estimate a single complex image. The parameter `lam` controls L2 regularization. We project the estimate back into coil images and combine them with RSS for evaluation.

Magnitude NRMSE is the L2 norm of the difference between the reconstruction and the reference, divided by the reference L2 norm. Neither method receives a separate intensity adjustment.

<details>
<summary>Array conventions and numerical checks</summary>

The image `x` has shape `(H, W)`. Coil maps and measurements have shape `(C, H, W)`, with the coil axis first and PE last. The Boolean mask `(W,)` broadcasts across coils and readout samples. The FFT is centered and orthonormal on the last two axes.

CG solves (AᴴA + λI)x = Aᴴy without constructing an encoding matrix. The undersampled demo uses λ = 10⁻⁴, a relative tolerance of 10⁻⁹ and a maximum of 300 iterations. It recomputes the relative normal-equation residual after convergence.

| Numerical check | Example CPU run |
|---|---:|
| FFT round-trip relative error | 4.13 × 10⁻¹⁶ |
| Complex inner-product adjoint error | 3.07 × 10⁻¹⁵ |
| Fully sampled complex NRMSE, 32 × 32 | 4.25 × 10⁻¹⁶ |
| Undersampled CG iterations | 198 |
| Final relative normal-equation residual | 9.25 × 10⁻¹⁰ |

Floating-point results and iteration counts may vary slightly across environments.

</details>

## Development results on fastMRI

### Reviewed development set · 8 volumes

We evaluated one middle slice from each of **eight previously reviewed axial T2-weighted brain volumes**. Both acceleration settings used the same slices and included 24 central PE lines in the sampling budget. We compared unscaled magnitudes in a common center crop against the stored RSS reference.

| Development comparison | 2× | 4× |
|---|---:|---:|
| Median paired change in NRMSE, 16 × 16 vs. 24 × 24 calibration | +0.359 pp | +0.298 pp |
| Relative reduction in mean NMSE with reference-guided selection | 1.502% | 1.499% |

**Calibration size.** We kept the measurements fixed and reduced only the central block available to ESPIRiT for estimating coil maps. Positive values indicate higher NRMSE with the smaller block, in percentage points (pp). The median paired difference between the changes at 4× and 2× was −0.069 pp.

**Selection upper bound.** For each volume, we used the reference to choose the best of seven CG configurations. The baseline was the best single configuration across all eight volumes at each acceleration. NMSE is the square of NRMSE. The limited reduction in mean NMSE did not justify proceeding to a held-out measurement selector.

### Same-batch pilot · 10 previously unseen volumes

We screened the same fastMRI batch in archive order, excluding reviewed volumes, duplicates and identifiable related exams. Before scoring, we locked ten eligible volumes and one middle slice per volume. **CG-SENSE improved on zero filling within the common support in 10/10 volumes. The ranking reversed over the full crop in 4/10. In 3 of those 4, the fixed-support lower bound alone exceeded the full-crop zero-filled error.** All ten pairs were evaluable.

| Fixed 2× comparison, one middle slice per volume | Development (reviewed) | Same-batch pilot (unseen before scoring) |
|---|---:|---:|
| Lower CG-SENSE NRMSE within the common support | 8/8 | 10/10 |
| Lower CG-SENSE NRMSE inside support but higher over the full crop | 3/8 | 4/10 |
| Reversals where the bound strictly exceeded full-crop zero-filled NRMSE | 2/3 | 3/4 |

Both cohorts used exact 2× sampling with 24 central lines in the budget. CG-SENSE used a single set of ESPIRiT maps estimated from the central 24 × 24 block, an eigenvalue cutoff of 0.95 and λ = 0.01. The methods shared complex measurements, crop and unscaled RSS reference. We evaluated both inside the region where the coil maps were nonzero. In the pilot, the median paired change in NRMSE (CG-SENSE minus zero filling) was −8.293 percentage points inside support and −2.297 points over the full crop.

The output RSS(Sx) vanishes outside support. Its full-crop NRMSE is therefore at least **the square root of the fraction of reference energy outside support**. In three reversals even a perfect fit inside that fixed support could not beat zero filling. The bound alone was inconclusive for the fourth. The excluded region may contain low-signal tissue and noise, so the comparison cannot establish tissue loss.

**Scope.** We report the cohorts separately. This single-slice pilot checks the observation in new volumes from the same batch. It establishes neither subject independence nor performance in a new domain. Both cohorts have now been reviewed and are excluded from future blind testing.

### Two separate implementation checks

- **Synthetic coil mismatch.** With the noiseless phantom and measurements fixed, we changed only the maps used in the inverse problem. Full-image NRMSE was 0.290% with exact maps, 1.637% with smooth relative gain and phase errors, and 0.816% with a one-pixel PE shift. These artificial perturbations cannot quantify the effects of motion in real scans.
- **Wavelet-SENSE.** On two reviewed development volumes, we reused the measurements and maps of the fixed development CG configuration (2×, 24 × 24, cutoff 0.90). Full-crop NRMSE changed from 7.02% to 6.87% and from 17.82% to 17.81%. Both wavelet solves converged and took longer. This was a numerical smoke test. The ten-volume pilot did not evaluate Wavelet-SENSE.

## Tests

After installing the demo dependencies, run the synthetic tests with the following commands.

```sh
python -m pip install pytest
python -m pytest -q tests/test_phantom.py tests/test_sense.py tests/test_synthetic_demo.py
```

The full suite also uses SigPy and in-memory HDF5 fixtures. It runs without real scans.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Data access and attribution

The development analysis used data from the [NYU fastMRI Initiative](https://fastmri.med.nyu.edu/). Its investigators supplied the data and did not participate in this analysis or report. Consult the dataset sharing agreement before use.

- [Knoll et al., 2020](https://doi.org/10.1148/ryai.2020190007)
- [Zbontar et al., 2018](https://arxiv.org/abs/1811.08839)

If you have authorized multi-coil HDF5 data, run `python -m experiment.wp0_slice --help` after installing the development dependencies. The paired experiments require local audit records and prior outputs. Keep measurements, real reconstructions and local manifests outside the repository.

[Slice audit](experiment/wp0_slice.py) · [Development cohort](experiment/wp0_dev.py) · [2× comparison](experiment/wp2_pair.py) · [4× comparison](experiment/wp2_r4.py) · [Map support study](experiment/wp2_crop.py)

*For research and education only.*
