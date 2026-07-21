"""
check_alignment.py — do the SEVA obj orbit and the GT target orbit share a
camera path? CPU only, no model, no sampling. Run from wan_5b_swap/.

WHY THIS MATTERS
The training loss asks the model to turn the obj orbit into the GT orbit,
frame by frame. That is only a material-transfer task if the two orbits view
the object from the SAME angles. If they don't, the loss is also demanding a
pose change the model was never told about, and no amount of loss tuning or
knob tuning fixes it.

READING THE RESULT (obj-vs-gt silhouette IoU, per frame):
  ~0.95+                supervision is sound. Shape failure is the model's.
                        Next: obj-stream control (--save_all_streams).
  ~0.4-0.6              orbits are misaligned. This is a data-pipeline bug and
                        outranks every training change. Note the model's own
                        output IoU for these items was 0.43-0.49.
  high at frame 0,      orbits start together and diverge -> different rotation
  falling after         direction, speed, or frame count. Check the drift line.

  1416_small_rocks is a sphere: its IoU is orientation-invariant and should be
  near 1.0 in every case. If it isn't, the check itself is wrong.

  python check_alignment.py
"""

import os
import sys

import numpy as np

from rescore import load_dir, _fg, resolve, resolve_gt

ITEMS = [
    "1347_metal_bumpy_squares",
    "1586_cobblestones",
    "1416_small_rocks",
]

print(f"{'item':<28} {'mean':>7} {'min':>7} {'frame0':>7} {'last':>7} {'drift':>8}  n")
print("-" * 78)

rows = []
for item in ITEMS:
    try:
        seva = resolve(item)
        gt_dir = resolve_gt(item)
    except Exception as e:
        print(f"{item:<28} RESOLVE FAILED: {e}")
        continue
    if gt_dir is None:
        print(f"{item:<28} NO GT DIR")
        continue

    obj = np.stack(load_dir(os.path.join(seva, "obj"))[:21])
    gt = np.stack(load_dir(gt_dir)[:21])
    n = min(len(obj), len(gt))
    o, g = _fg(obj[:n]), _fg(gt[:n])

    per = np.array([(o[i] & g[i]).sum() / ((o[i] | g[i]).sum() + 1e-6) for i in range(n)])
    drift = per[-1] - per[0]
    rows.append((item, per, n))
    print(f"{item:<28} {per.mean():>7.3f} {per.min():>7.3f} {per[0]:>7.3f} "
          f"{per[-1]:>7.3f} {drift:>+8.3f}  {n}")

if not rows:
    sys.exit("nothing scored")

# --- reversed-direction probe -------------------------------------------
# If the GT orbit rotates the opposite way, IoU against the reversed GT
# sequence will be much higher than against the forward one.
print("\nreversed-GT probe (higher than forward => GT orbit runs backwards):")
for item, fwd, n in rows:
    seva, gt_dir = resolve(item), resolve_gt(item)
    obj = np.stack(load_dir(os.path.join(seva, "obj"))[:21])[:n]
    gt = np.stack(load_dir(gt_dir)[:21])[:n][::-1]
    o, g = _fg(obj), _fg(gt)
    rev = np.mean([(o[i] & g[i]).sum() / ((o[i] | g[i]).sum() + 1e-6) for i in range(n)])
    flag = "  <-- REVERSED" if rev > fwd.mean() + 0.15 else ""
    print(f"  {item:<28} forward={fwd.mean():.3f}  reversed={rev:.3f}{flag}")

# --- best constant frame offset -----------------------------------------
# If the orbits are aligned but phase-shifted by k frames, IoU peaks at k.
print("\nbest constant frame offset (peak away from 0 => phase shift):")
for item, fwd, n in rows:
    seva, gt_dir = resolve(item), resolve_gt(item)
    obj_all = np.stack(load_dir(os.path.join(seva, "obj"))[:21])
    gt_all = np.stack(load_dir(gt_dir)[:21])
    best, best_k = -1.0, 0
    for k in range(-5, 6):
        idx = [(i + k) % len(gt_all) for i in range(n)]
        o, g = _fg(obj_all[:n]), _fg(gt_all[idx])
        v = np.mean([(o[i] & g[i]).sum() / ((o[i] | g[i]).sum() + 1e-6) for i in range(n)])
        if v > best:
            best, best_k = v, k
    flag = "  <-- PHASE SHIFT" if best_k != 0 and best > fwd.mean() + 0.10 else ""
    print(f"  {item:<28} best_k={best_k:+d}  iou={best:.3f} (k=0: {fwd.mean():.3f}){flag}")

print("\nCompare against your model's output silhouette_iou from rescored.json:")
print("  metal_bumpy 0.433 | cobblestones 0.494 | small_rocks 0.975")
print("If obj-vs-gt lands near those numbers, the model is reproducing the orbit")
print("it was given and the GT is elsewhere -- fix the data, not the training.")