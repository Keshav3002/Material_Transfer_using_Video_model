"""
check_motion.py — is the output actually rotating, or effectively static?

WHY THIS EXISTS
Every metric used so far is blind to motion:
  silhouette_iou   high for a frozen video if the silhouette is near
                   rotation-invariant (a sphere: trivially; metal_bumpy: aspect
                   stayed 1.553 for all 24 frames, so possibly)
  transfer_ratio   mean colour, which neutralize_mid_condition sets on the
                   CONDITIONING image -- a static repeat of it scores well
  texture_ratio    gradient energy; a static textured image scores ~1.0
  gt_rmse_fg       moderate for a static video, since GT does rotate

A video that simply repeats the conditioning frame would pass all four.

WHAT THIS MEASURES
  temporal_delta      mean |frame[t] - frame[t-1]| over the foreground.
                      Compare against the SAME quantity on the true obj orbit.
                      ratio << 1 means the output moves far less than it should.
  iou_vs_frame0       silhouette IoU of generated frame t against orbit frame 0.
                      If this is as high as iou_vs_orbit_t, the silhouette
                      carries no rotation information and IoU proved nothing.
  iou_vs_orbit_t      silhouette IoU against the CORRECT orbit frame.
  discrimination      iou_vs_orbit_t - iou_vs_frame0. Near zero means the metric
                      cannot tell a rotating video from a frozen one for this
                      object, whatever the absolute IoU says.

READING IT
  delta_ratio ~1.0, discrimination > 0.1   genuinely rotating
  delta_ratio < 0.3                        near-static output
  discrimination ~0                        IoU was uninformative here; judge on
                                           delta_ratio alone

Run over every variant so the configs can be compared -- particularly the
_none control (learned weights) against the pure_k runs. If the control rotates
and pure_k does not, pure-K routing broke temporal dynamics and the "win" was an
artifact of motion-blind metrics.

  python check_motion.py --dir outputs/teacher_force
  python check_motion.py --dir outputs/material_transfer --pred_sub pred
"""

import argparse
import os

import numpy as np

from rescore import load_dir, resolve, strip_stream


def fg(a):
    return a.mean(-1) < 0.9


def temporal_delta(frames):
    """Mean absolute inter-frame change, restricted to pixels that are
    foreground in either frame (background is constant white and would dilute)."""
    d = []
    for i in range(1, len(frames)):
        m = fg(frames[i]) | fg(frames[i - 1])
        if m.sum() < 50:
            continue
        d.append(float(np.abs(frames[i] - frames[i - 1]).mean(-1)[m].mean()))
    return float(np.mean(d)) if d else 0.0


def iou(a, b):
    return float((a & b).sum() / ((a | b).sum() + 1e-6))


parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="outputs/teacher_force")
parser.add_argument("--pred_sub", default="",
                    help="subdirectory holding the frames, e.g. 'pred' for material_transfer")
args = parser.parse_args()

print(f"{'run':<46} {'delta':>7} {'truth':>7} {'ratio':>7} {'iou@t':>7} {'iou@0':>7} {'disc':>6}  verdict")
print("-" * 108)

for d in sorted(os.listdir(args.dir)):
    p = os.path.join(args.dir, d)
    if args.pred_sub:
        p = os.path.join(p, args.pred_sub)
    if not os.path.isdir(p):
        continue
    if not any(f.lower().endswith(".png") for f in os.listdir(p)):
        continue

    base = strip_stream(d)
    try:
        seva = resolve(base)
    except Exception as e:
        print(f"{d[:46]:<46} resolve failed: {e}")
        continue

    gen = load_dir(p)
    truth = load_dir(os.path.join(seva, "obj"))
    if len(gen) < 2 or len(truth) < 2:
        continue

    dg = temporal_delta(gen)
    dt = temporal_delta(truth)
    ratio = dg / (dt + 1e-9)

    # generated frame t is orbit frame t+1 (frame 0 is the conditioning frame)
    n = min(len(gen), len(truth) - 1)
    f0 = fg(truth[0])
    iou_t = float(np.mean([iou(fg(gen[i]), fg(truth[i + 1])) for i in range(n)]))
    iou_0 = float(np.mean([iou(fg(gen[i]), f0) for i in range(n)]))
    disc = iou_t - iou_0

    if ratio < 0.3:
        verdict = "NEAR-STATIC"
    elif ratio < 0.6:
        verdict = "under-moving"
    elif abs(disc) < 0.05:
        verdict = "moving; IoU uninformative"
    else:
        verdict = "rotating"

    print(f"{d[:46]:<46} {dg:>7.4f} {dt:>7.4f} {ratio:>7.2f} "
          f"{iou_t:>7.3f} {iou_0:>7.3f} {disc:>+6.3f}  {verdict}")

print("\ndelta = mean |frame[t]-frame[t-1]| over foreground; truth = same on the real orbit.")
print("ratio << 1 means the output changes far less across the orbit than it should.")
print("disc = iou@t - iou@0; near zero means silhouette IoU could not distinguish a")
print("rotating video from a frozen one for this object, whatever its absolute value.")