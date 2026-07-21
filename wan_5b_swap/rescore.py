"""
rescore.py — recompute validation metrics from ALREADY-SAVED frames. No GPU.

eval_ckpt.py writes every generated frame under
    <out>/<ckpt_basename>_<mode>/<item>/000.png ...
so any metric change can be applied retroactively without re-sampling.

Fixes the foreground-mask inconsistency in the original metrics: gt_rmse was
computed over the whole frame while gt_color_l2 was computed over the foreground
only. For a tall narrow object on a white background the whole-frame RMSE is
dominated by background pixels that are trivially correct, which is why
cobblestones showed gt_color_l2=0.315 alongside gt_rmse=0.128. Both numbers are
now reported, foreground and full, so they can be compared directly.

  python rescore.py --val_dir outputs/val_baseline
  python rescore.py --val_dir outputs/val_baseline --out rescored.json
"""

import argparse
import json
import os
import re
import numpy as np
from PIL import Image

SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"
TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"
SIZE = (480, 480)


def load_rgb(path, size=SIZE):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


def load_dir(folder, limit=None):
    fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if limit:
        fs = fs[:limit]
    return [np.asarray(load_rgb(os.path.join(folder, f))).astype(np.float32) / 255.0 for f in fs]


def _fg(arr):
    return arr.mean(-1) < 0.9


def _stats(arr):
    m = _fg(arr)
    if m.sum() < 100:
        return None, None, None
    g = arr.mean(-1)
    gy, gx = np.gradient(g)
    ys, xs = np.where(m)
    h = max(ys.max() - ys.min(), 1)
    w = max(xs.max() - xs.min(), 1)
    return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100), h / w


def score(pred, ref_img, obj_img, gt=None, obj_orbit=None):
    """pred: list of HxWx3 float arrays (generated, conditioning frame already excluded)."""
    cols, texs, aspects = [], [], []
    for a in pred:
        c, t, asp = _stats(a)
        if c is not None:
            cols.append(c); texs.append(t); aspects.append(asp)
    if not cols:
        return {"degenerate": True}

    out_rgb = np.mean(cols, 0)
    ref_rgb, ref_tex, ref_aspect = _stats(ref_img)
    obj_rgb, _, obj_aspect = _stats(obj_img)
    d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
    d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
    aspects = np.array(aspects)
    drift = float(aspects[-1] - aspects[0]) if len(aspects) > 1 else 0.0

    m = {
        "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),
        "dist_to_ref": round(d_ref, 4),
        "dist_to_obj": round(d_obj, 4),
        "texture_ratio": round(float(np.mean(texs)) / (ref_tex + 1e-6), 4),
        "out_texture_energy": round(float(np.mean(texs)), 3),
        "ref_texture_energy": round(ref_tex, 3),
        "aspect_drift": round(drift, 4),
        "obj_aspect_ratio": round(float(obj_aspect), 3),
        "shape_warning": bool(abs(drift) > 0.3),
        "shape_test_valid": bool(abs(float(obj_aspect) - 1.0) > 0.25),
    }

    if gt:
        n = min(len(pred), len(gt))
        P = np.stack(pred[:n]); G = np.stack(gt[:n])
        fg = _fg(P) | _fg(G)                       # union: catches silhouette mismatch
        se = ((P - G) ** 2).mean(-1)
        m["gt_rmse_fg"] = round(float(np.sqrt(se[fg].mean())), 4)      # PRIMARY
        m["gt_rmse_full"] = round(float(np.sqrt(se.mean())), 4)        # background-diluted
        m["fg_frac"] = round(float(fg.mean()), 4)
        gt_cols = [c for c, _, _ in (_stats(a) for a in G) if c is not None]
        if gt_cols:
            m["gt_color_l2"] = round(float(np.linalg.norm(out_rgb - np.mean(gt_cols, 0))), 4)
        # IoU of silhouettes: direct shape-fidelity number, independent of orbit closure
        inter = (_fg(P) & _fg(G)).sum()
        union = fg.sum()
        m["silhouette_iou"] = round(float(inter / (union + 1e-6)), 4)

    if obj_orbit:
        # Per-frame aspect trajectory vs the object's OWN orbit. Immune to the
        # orbit-closure assumption baked into first-vs-last drift, and catches
        # migration that happens mid-orbit and partially recovers.
        n = min(len(pred), len(obj_orbit))
        oa = [a for _, _, a in (_stats(x) for x in obj_orbit[:n]) if a is not None]
        pa = aspects[:len(oa)]
        if len(oa) and len(pa):
            k = min(len(oa), len(pa))
            m["aspect_traj_mae"] = round(float(np.abs(np.array(pa[:k]) - np.array(oa[:k])).mean()), 4)

    return m


def aggregate(per_item):
    out = {}
    for k in ["gt_rmse_fg", "gt_color_l2", "silhouette_iou", "texture_ratio",
              "transfer_ratio", "aspect_drift", "aspect_traj_mae", "gt_rmse_full"]:
        v = [d[k] for d in per_item.values() if k in d]
        if v:
            out[k] = round(float(np.mean(v)), 4)
    for k, fn, lbl in [("gt_rmse_fg", max, "worst_gt_rmse_fg"),
                       ("gt_color_l2", max, "worst_gt_color_l2"),
                       ("silhouette_iou", min, "worst_silhouette_iou")]:
        v = [d[k] for d in per_item.values() if k in d]
        if v:
            out[lbl] = round(float(fn(v)), 4)
    d = [abs(x["aspect_drift"]) for x in per_item.values() if "aspect_drift" in x]
    if d:
        out["max_abs_aspect_drift"] = round(float(max(d)), 4)
    out["n_shape_warnings"] = sum(1 for x in per_item.values() if x.get("shape_warning"))
    return out


STREAM_SUFFIXES = ("_none", "_obj", "_both", "_ref", "__obj", "__ref")
_STREAM_RE = re.compile(r"__?(none|obj|both|ref)(_[^/]*)?$")


def strip_stream(name):
    """Directory names are <item>_<stream>[_<tag>] (teacher_force) or
    <item>__<stream> (eval_ckpt). Cut the stream marker and everything after it
    so the SEVA/target lookup sees the bare item name."""
    return _STREAM_RE.sub("", name)


def _prefix_match(root, item, require_sub=None):
    """Saved frame dirs were truncated to 80 chars by an earlier swap_eval bug,
    so exact lookup fails. Match by prefix and require a unique hit."""
    for cand in (item, item + "_orbit"):
        p = os.path.join(root, cand)
        if os.path.isdir(p) and (require_sub is None or os.path.isdir(os.path.join(p, require_sub))):
            return p
    hits = [d for d in sorted(os.listdir(root))
            if d.startswith(item) and os.path.isdir(os.path.join(root, d))
            and (require_sub is None or os.path.isdir(os.path.join(root, d, require_sub)))]
    if len(hits) == 1:
        return os.path.join(root, hits[0])
    if len(hits) > 1:
        raise ValueError(f"truncated name {item!r} is ambiguous in {root}: {hits}")
    return None


def resolve(item):
    """Item dir names may carry an _orbit suffix and may be prefix-truncated."""
    p = _prefix_match(SEVA_ROOT, item, require_sub="ref")
    if p is None:
        raise FileNotFoundError(f"no SEVA dir for {item}")
    return p


def resolve_gt(item):
    """Target dirs have no _orbit suffix; also prefix-matched."""
    return _prefix_match(TARGET_ROOT, item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_dir", default="/home/keshav/FROMAT/DiffSynth-Studio/wan_5b_swap/outputs/teacher_force")
    parser.add_argument("--out", default=None)
    parser.add_argument("--flat", action="store_true",
                        help="val_dir contains item dirs directly (teacher_force layout: "
                             "<out>/<item>_<stream>/*.png) rather than <out>/<mode>/<item>/*.png")
    args = parser.parse_args()

    # Auto-detect layout: if a subdir holds PNGs directly, it is flat.
    def _is_flat(d):
        for sub in sorted(os.listdir(d))[:4]:
            p = os.path.join(d, sub)
            if os.path.isdir(p) and any(f.lower().endswith(".png") for f in os.listdir(p)):
                return True
        return False

    flat = args.flat or _is_flat(args.val_dir)
    if flat:
        modes = ["."]
        print(f"(flat layout detected: scoring item dirs directly under {args.val_dir})")
    else:
        modes = sorted(d for d in os.listdir(args.val_dir)
                       if os.path.isdir(os.path.join(args.val_dir, d)))
    results = {}
    for mode_dir in modes:
        root = os.path.join(args.val_dir, mode_dir)
        per_item = {}
        for item in sorted(os.listdir(root)):
            pred_dir = os.path.join(root, item)
            if not os.path.isdir(pred_dir):
                continue
            if not any(f.lower().endswith((".png", ".jpg")) for f in os.listdir(pred_dir)):
                continue
            base = strip_stream(item)
            seva = resolve(base)
            ref_files = sorted(os.listdir(os.path.join(seva, "ref")))
            obj_files = sorted(os.listdir(os.path.join(seva, "obj")))
            ref_img = np.asarray(load_rgb(os.path.join(seva, "ref", ref_files[0]))).astype(np.float32) / 255.0
            obj_img = np.asarray(load_rgb(os.path.join(seva, "obj", obj_files[0]))).astype(np.float32) / 255.0

            pred = load_dir(pred_dir)
            gt_dir = resolve_gt(base)
            gt = load_dir(gt_dir) if gt_dir else None
            if gt is None:
                print(f"  WARNING: no GT for {item} -- gt_* metrics will be missing")
            obj_orbit = load_dir(os.path.join(seva, "obj"))

            per_item[item] = score(pred, ref_img, obj_img, gt, obj_orbit)
            print(f"[{mode_dir}] {item[:55]:<55} "
                  f"rmse_fg={per_item[item].get('gt_rmse_fg')} "
                  f"col={per_item[item].get('gt_color_l2')} "
                  f"iou={per_item[item].get('silhouette_iou')} "
                  f"traj={per_item[item].get('aspect_traj_mae')}")

        agg = aggregate(per_item)
        agg["_per_item"] = per_item
        results[mode_dir] = agg
        print(f"\n=== {mode_dir} ===")
        print(json.dumps({k: v for k, v in agg.items() if not k.startswith("_")}, indent=2))
        print()

    out_path = args.out or os.path.join(args.val_dir, "rescored.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Written to {out_path}")