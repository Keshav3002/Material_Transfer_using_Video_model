"""
check_degenerate.py — is the output a coherent object in the wrong shape, or has
it degenerated?

Silhouette IoU cannot tell these apart: an object that dissolves, one that fills
the frame, and one that is simply the wrong shape can all score 0.10. Foreground
fraction and bounding box do distinguish them.

Context: with pure-obj K routing (swp=[0,0,1], k_scale=1.0, v_scale=0) and the
obj stream pinned to the true orbit,
    metal_bumpy  0.445 -> 0.975   (works)
    cobblestones 0.500 -> 0.246   (curve decays to 0.10)
Same config, opposite outcomes. Cobblestones is the thin one: aspect 2.384,
fg_frac ~0.15, versus metal at 1.553 and ~0.29.

READING IT
  fg_frac -> ~0        object dissolving. k_scale=1.0 is unstable here.
  fg_frac -> large     object exploding, or the background collapsing.
  fg_frac stable       a real object in the wrong shape -- the interesting case,
                       and the one where the k_scale sweep is worth running.

Then LOOK AT THE FRAMES. Every number in this project has been a proxy; at this
point five seconds of eyes settles what the metrics cannot.

  python check_degenerate.py
  python check_degenerate.py --dir outputs/teacher_force
"""

import argparse
import os

import numpy as np

from rescore import load_dir, resolve

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="outputs/teacher_force")
parser.add_argument("--items", nargs="*",
                    default=["1586_cobblestones", "1347_metal_bumpy_squares", "1416_small_rocks"])
args = parser.parse_args()

print(f"{'item / run':<44} {'fg@1':>6} {'fg@mid':>7} {'fg@end':>7} {'truth':>7}  verdict")
print("-" * 92)

for item in args.items:
    matches = sorted(d for d in os.listdir(args.dir)
                     if d.startswith(item) and os.path.isdir(os.path.join(args.dir, d)))
    if not matches:
        print(f"{item:<44} no output dir found")
        continue

    # reference foreground fraction from the object's real orbit
    try:
        truth = load_dir(os.path.join(resolve(item), "obj"))
        truth_fg = float(np.mean([(f.mean(-1) < 0.9).mean() for f in truth]))
    except Exception:
        truth_fg = float("nan")

    for d in matches:
        fr = load_dir(os.path.join(args.dir, d))
        fg = np.array([(f.mean(-1) < 0.9).mean() for f in fr])
        n = len(fg)

        if fg[-1] < 0.02:
            verdict = "DISSOLVING"
        elif fg[-1] > 3 * truth_fg:
            verdict = "EXPLODING"
        elif abs(fg[-1] - truth_fg) / (truth_fg + 1e-6) < 0.4:
            verdict = "coherent, wrong shape"
        else:
            verdict = "size drift"

        label = d if len(d) <= 43 else d[:20] + ".." + d[-21:]
        print(f"{label:<44} {fg[0]:>6.3f} {fg[n//2]:>7.3f} {fg[-1]:>7.3f} "
              f"{truth_fg:>7.3f}  {verdict}")

        # bounding box of the last frame: catches an object that keeps its area
        # but smears across the frame
        m = fr[-1].mean(-1) < 0.9
        if m.sum() > 50:
            ys, xs = np.nonzero(m)
            bh, bw = ys.max() - ys.min(), xs.max() - xs.min()
            fill = m.sum() / max(bh * bw, 1)
            print(f"{'':<44} last-frame bbox {bh}x{bw}, bbox fill {fill:.2f}"
                  + ("   <- low fill = smeared/fragmented" if fill < 0.35 else ""))

print("\nfg_frac is the fraction of pixels that are foreground (mean RGB < 0.9).")
print("Now open the frames:")
for item in args.items[:1]:
    matches = [d for d in os.listdir(args.dir) if d.startswith(item)]
    if matches:
        print(f"  {os.path.join(args.dir, matches[0])}/")