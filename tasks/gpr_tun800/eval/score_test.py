"""Post-hoc test scoring of a final model (task owner only; never run during a search). User 2026-11-18: test is run
once, after the run, for the final pick. Usage: score_test.py <outputs dir with pred/test.npy> ..."""
import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import score as SC
from evaluate import DATA, SPLITS, check, targets
ids = json.load(open(SPLITS))["test"]
for out in sys.argv[1:]:
    t = np.load(f"{out}/pred/test.npy", allow_pickle=False)
    if not check(t, len(ids)):
        print(out, "bad test.npy"); continue
    r = SC.score(t, targets(ids))
    print(json.dumps({"outputs": out, "test_ssim": r["ssim"], "test_mse": r["mse"],
                      "test_ssim_per_sample_mean": float(np.mean(r["ssim_per_sample"]))}))
