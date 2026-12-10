"""Build the GPR Tun-800 data view (task package, hidden; run once by the task author).
<view>/{train,val,test}/geometry/<sid>.npy : (2,256,256) float32 [eps_r, sigma (S/m)], surface at the top
                                             (hard links of dataset/GPR/raw_geometry, resolved; no symlinks)
<view>/{train,val}/bscan/<sid>.npy         : (256,256) float32 target B-scan in [0,1] (dataset/gpr_tun800/bscans)
<view>/splits.json                         : the train / val / test sample ids (paper split)
Test B-scans are never in the view."""
import json, os, sys
from pathlib import Path
D = Path(__file__).resolve().parents[3] / "dataset"; V = Path(sys.argv[1])
sp = json.load(open(D / "gpr_tun800/dataset_splits.json"))
for split, ids in sp.items():
    (V / split / "geometry").mkdir(parents=True, exist_ok=True)
    if split != "test":
        (V / split / "bscan").mkdir(parents=True, exist_ok=True)
    for s in ids:
        os.link(os.path.realpath(D / f"GPR/raw_geometry/{s}.npy"), V / split / "geometry" / f"{s}.npy")
        if split != "test":
            os.link(D / f"gpr_tun800/bscans/{s}.npy", V / split / "bscan" / f"{s}.npy")
json.dump(sp, open(V / "splits.json", "w"))   # paper order (the scorer batches in this order)
print({k: len(v) for k, v in sp.items()})
