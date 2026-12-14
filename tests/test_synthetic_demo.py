"""Exercise the public entry point without opening a dataset or a GUI."""
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image


def test_demo_cli(tmp_path):
    out = tmp_path / "synthetic demo"
    subprocess.run(
        [sys.executable, "-m", "experiment.wp1_synthetic", "--out", str(out)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["fft_rel_l2"] < 1e-10
    assert metrics["adjoint_rel"] < 1e-10
    assert metrics["full"]["complex_nrmse"] < 1e-10
    under = metrics["undersampled"]
    assert under["shape"] == [8, 128, 128]
    assert (under["lines"], under["acs"]) == (44, 16)
    assert under["effective_R"] == 128 / 44
    assert under["info"] == 0 and under["rel_residual"] < 1e-8
    assert 0 < under["cg_nrmse"] < .01 < under["zf_nrmse"]
    with Image.open(out / "sense.png") as image:
        assert image.format == "PNG"
        low, high = image.convert("L").getextrema()
        assert high - low > 100
