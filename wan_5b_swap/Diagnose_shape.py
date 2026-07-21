"""
diagnose_shape.py — is the shape actually wrong, or just framed differently?

Raw silhouette IoU punishes translation and scale as harshly as genuine shape
error. Before concluding "the model cannot hold geometry", separate the two:

  iou_raw          as-is
  iou_centered     generated mask shifted so centroids coincide  -> removes translation
  iou_norm         also uniformly scaled so areas match          -> removes scale
                                                                    (preserves ASPECT,
                                                                     which is the thing
                                                                     we actually care about)

READING IT
  iou_norm ~0.9, iou_raw ~0.6   -> shape is fine, framing differs. Not a model
                                   failure; fix the comparison or the render
                                   conventions. Nothing to train.
  iou_norm ~= iou_raw ~0.6      -> genuine shape error. The silhouette really is
                                   wrong after alignment.

Also prints the per-frame IoU curve. A curve that starts high and decays means
temporal degradation from the conditioning frame; a flat low curve means the
object is wrong from frame 1, which points at conditioning rather than drift.

  python diagnose_shape.py --val_dir outputs/val_baseline
"""

import argparse
import os

import numpy as np
from PIL import Image

from rescore import load_dir, _fg, resolve


def centroid(m):
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    return ys.mean(), xs.mean()


def shift_to(m, dy, dx):
    return np.roll(np.roll(m, int(round(dy)), axis=0), int(round(dx)), axis=1)


def scale_mask(m, factor):
    """Uniform scale about the image centre. Preserves aspect ratio."""
    h, w = m.shape
    nh, nw = max(1, int(round(h * factor))), max(1, int(round(w * factor)))
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((nw, nh), Image.NEAREST)
    a = np.asarray(im) > 127
    out = np.zeros_like(m)
    if factor <= 1.0:
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = a
    else:
        y0, x0 = (nh - h) // 2, (nw - w) // 2
        out[:, :] = a[y0:y0 + h, x0:x0 + w]
    return out


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / (u + 1e-6))


def align_score(gen, truth):
    raw, cen, nrm, ratios = [], [], [], []
    n = min(len(gen), len(truth))
    for i in range(n):
        g, t = _fg(gen[i]), _fg(truth[i])
        if g.sum() < 50 or t.sum() < 50:
            continue
        raw.append(iou(g, t))

        cg, ct = centroid(g), centroid(t)
        gc = shift_to(g, ct[0] - cg[0], ct[1] - cg[1])
        cen.append(iou(gc, t))

        ratio = np.sqrt(t.sum() / max(g.sum(), 1))
        ratios.append(float(np.sqrt(g.sum() / max(t.sum(), 1))))
        gs = scale_mask(g, ratio)
        cs, cts = centroid(gs), ct
        if cs is not None:
            gs = shift_to(gs, cts[0] - cs[0], cts[1] - cs[1])
        nrm.append(iou(gs, t))
    return np.array(raw), np.array(cen), np.array(nrm), np.array(ratios)


parser = argparse.ArgumentParser()
parser.add_argument("--val_dir", default="outputs/val_baseline")
args = parser.parse_args()

for mode_dir in sorted(d for d in os.listdir(args.val_dir)
                       if os.path.isdir(os.path.join(args.val_dir, d))):
    root = os.path.join(args.val_dir, mode_dir)
    entries = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p) or d.endswith("__ref"):
            continue
        if d.endswith("__obj"):
            entries.append((d[: -len("__obj")], p, "obj"))
        else:
            entries.append((d, p, "mid"))
    if not entries:
        continue

    print(f"\n=== {mode_dir} ===")
    print(f"{'item':<32} {'str':<4} {'iou_raw':>8} {'iou_cen':>8} {'iou_norm':>9} {'area_ratio':>11}")
    print("-" * 78)
    curves = {}
    for item, path, stream in entries:
        gen = load_dir(path)
        # obj stream is compared to the object's own orbit; mid stream too --
        # obj-vs-GT IoU is 0.92-0.99, so the obj orbit is a valid stand-in for GT
        truth = load_dir(os.path.join(resolve(item), "obj"))
        raw, cen, nrm, ratios = align_score(gen, truth)
        if len(raw) == 0:
            continue
        curves[(item, stream)] = raw
        print(f"{item[:32]:<32} {stream:<4} {raw.mean():>8.3f} {cen.mean():>8.3f} "
              f"{nrm.mean():>9.3f} {ratios.mean():>11.3f}")

    print("\nper-frame iou_raw (frame 1 -> last):")
    for (item, stream), c in curves.items():
        step = max(1, len(c) // 8)
        pts = " ".join(f"{v:.2f}" for v in c[::step])
        print(f"  {item[:26]:<26} {stream:<4} {pts}")

    print("\narea_ratio > 1 = generated object is LARGER than the reference orbit's.")
    print("If iou_norm is much higher than iou_raw, the shape is right and the")
    print("framing differs -- that is not a geometry failure.")