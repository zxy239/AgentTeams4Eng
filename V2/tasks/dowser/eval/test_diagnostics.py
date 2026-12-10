"""Checks of the evaluator's error profile (run with envs/dowser/bin/python)."""
from pathlib import Path
import sys, numpy as np, tempfile, os, json
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E
h, w = 300, 400
g = np.zeros((h, w), np.uint8); g[100:200, 100:300] = 1; g[20:23, 20:23] = 1          # one large, one tiny region
same = E._diag_image(g.copy(), g)
assert abs(same["boundary_iou"] - 1) < 1e-9 and abs(same["boundary_f"] - 1) < 1e-9 and same["fp_rate"] == 0
shift = np.zeros_like(g); shift[104:204, 100:300] = 1                                  # edges off by 4 px, tiny missed
d = E._diag_image(shift, g)
assert d["boundary_iou"] < 1 and d["inner_iou_fg"] > d["band_iou_fg"], d
assert d["regions"]["small"] == [0, 1] and d["regions"]["large"] == [1, 1], d["regions"]
empty = E._diag_image(np.zeros_like(g), g)
assert empty["fn_rate"] == 1.0 and empty["boundary_f"] == 0.0
with tempfile.TemporaryDirectory() as t:
    E._error_map(shift, g, None, os.path.join(t, "e.jpg"))
    from PIL import Image
    a = np.asarray(Image.open(os.path.join(t, "e.jpg")))
    assert a.shape[2] == 3 and ((a[..., 0] > 180) & (a[..., 2] < 90)).any() and ((a[..., 2] > 200) & (a[..., 0] < 90)).any()
print("diagnostics ok", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()})[:300])
