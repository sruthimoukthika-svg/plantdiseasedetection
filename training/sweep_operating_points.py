#!/usr/bin/env python3
#!/usr/bin/env python3
"""Stage 4e: operating-point frontier for every trained variant.

Comparing two models at the same in-distribution accept rate is one
choice, but it lets a model buy apparent usefulness with false accepts.

This sweeps the calibration percentile for each variant and reports, at
every point, the false-accept rate on each unsupported set alongside what
a user actually gets on PlantDoc's held-out test split - so the variants
can be compared at EQUAL SAFETY rather than at equal accept rate.

Every row is measured. Nothing here is interpolated or estimated: each
percentile is applied to the real signals and the real images are scored
through the real heads. The equal-safety table reports the best measured
row within each budget, so a budget that falls between two measured rows
is answered conservatively by the safer of them.

Writes evaluation_results/operating_point_frontier.json.

Usage: python3 training/sweep_operating_points.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import calibrate_rejection as CR  # noqa: E402
import config  # noqa: E402
import dataset as ds  # noqa: E402
import labels as L  # noqa: E402
import models  # noqa: E402

PLANTDOC = Path("/home/user/datasets_raw/plantdoc_images")
OOD_SETS = ("unsupported_lab_heldout", "unsupported_field", "non_plant_objects")


def embed_plantdoc_test(backbone, ck, cache: Path):
    """Embed PlantDoc's own test split, keeping the true (crop, condition)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], list(z["crop"]), list(z["cond"])
    feat, _ = models.load_backbone_for(backbone, ck)
    tf = ds.eval_transform(ck.get("image_size", ds.IMAGE_SIZE) if ck else ds.IMAGE_SIZE)
    xs, crops, conds = [], [], []
    for raw, (crop, cid) in L.PLANTDOC_EVAL.items():
        d = PLANTDOC / "test" / raw
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                im = Image.open(p).convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            xs.append(tf(im))
            crops.append(crop)
            conds.append(cid)
    with torch.no_grad():
        X = feat(torch.stack(xs)).numpy().astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, crop=np.array(crops), cond=np.array(conds))
    return X, crops, conds


def run(label, tag):
    ck = torch.load(config.checkpoint_path("efficientnet_b0", tag),
                    weights_only=False)
    fd = config.features_dir("efficientnet_b0", tag)
    meta = json.loads((fd / "meta.json").read_text())
    tr = np.load(fd / "train.npz")
    n_clean = len(tr["X"]) // meta["aug_passes"]
    Xs, cs, dsup = tr["X"][:n_clean], tr["crop"][:n_clean], tr["cond"][:n_clean]
    va = np.load(fd / "val.npz")

    crop_idx, cond_idx = dict(ck["crop_index"]), ck["condition_index"]
    unsup = ck["unsupported_class_index"]
    gate = models.LinearHead(ck["dim"], unsup + 1)
    gate.load_state_dict(ck["state"]["species_gate4"])
    gate.eval()
    heads = {}
    for crop in crop_idx:
        h = models.LinearHead(ck["dim"], len(cond_idx[crop]))
        h.load_state_dict(ck["state"][f"condition_heads.{crop}"])
        h.eval()
        heads[crop] = h

    gmap = {}
    for crop, ci in sorted(crop_idx.items()):
        for cid, k in sorted(cond_idx[crop].items(), key=lambda kv: kv[1]):
            gmap[(ci, k)] = len(gmap)
    ysup = np.array([gmap[(c, d_)] for c, d_ in zip(cs, dsup)])
    gcache = fd / "gaussians.npz"
    if gcache.exists():
        z = np.load(gcache)
        means, prec = z["means"], z["precision"]
    else:
        means, prec = CR.fit_gaussians(Xs, ysup, len(gmap))
        np.savez_compressed(gcache, means=means, precision=prec)

    def sig(X):
        with torch.no_grad():
            lg = gate(torch.from_numpy(X))
            return (lg.argmax(1).numpy(),
                    CR.mahalanobis_min(X, means, prec),
                    (-torch.logsumexp(lg, 1)).numpy())

    pv, mv, ev = sig(va["X"])
    ood = {}
    for name in OOD_SETS:
        c = fd / "ood" / f"{name}.npz"
        if c.exists():
            ood[name] = sig(np.load(c)["X"])

    Xp, crops_t, conds_t = embed_plantdoc_test(
        "efficientnet_b0", ck, fd / "plantdoc_test.npz")
    pp, mp, ep = sig(Xp)
    inv_crop = {v: k for k, v in crop_idx.items()}
    inv_cond = {c: {v: k for k, v in cond_idx[c].items()} for c in crop_idx}
    pd_pred = []
    with torch.no_grad():
        for i in range(len(Xp)):
            if pp[i] == unsup:
                pd_pred.append(None)
                continue
            crop = inv_crop[pp[i]]
            k = heads[crop](torch.from_numpy(Xp[i:i + 1])).argmax(1).item()
            pd_pred.append((crop, inv_cond[crop][k]))

    rows = []
    grid = [60.0 + 0.5 * i for i in range(81)]
    for pct in grid:
        tm, tev = float(np.percentile(mv, pct)), float(np.percentile(ev, pct))
        tpr = float(((pv != unsup) & (mv <= tm) & (ev <= tev)).mean())
        far = {}
        for name, (p_, m_, e_) in ood.items():
            far[name] = float(((p_ != unsup) & (m_ <= tm) & (e_ <= tev)).mean())
        acc_pd = (pp != unsup) & (mp <= tm) & (ep <= tev)
        useful = sum(1 for i in range(len(Xp))
                     if acc_pd[i] and pd_pred[i] == (crops_t[i], conds_t[i]))
        rows.append((pct, tpr, far, int(acc_pd.sum()), useful, len(Xp)))

    return rows


def best_at_field_far(rows, budget):
    """Most useful PlantDoc predictions available without exceeding a given
    false-accept rate on unsupported plants photographed in the field."""
    ok = [r for r in rows
          if r[2].get("unsupported_field", 1.0) <= budget + 1e-12]
    if not ok:
        return None
    return max(ok, key=lambda r: (r[4], r[1]))


def report(label, rows):
    print(f"\n### {label}")
    print("  pct    valTPR | FAR lab-heldout  FAR field  FAR nonplant | "
          "PlantDoc cover  useful")
    for pct, tpr, far, cov, useful, n in rows:
        if round(pct, 2) % 2 != 0:
            continue
        print(f"  {pct:6.2f}  {tpr:.4f} | "
              f"{far.get('unsupported_lab_heldout', float('nan')):14.4f}  "
              f"{far.get('unsupported_field', float('nan')):9.4f}  "
              f"{far.get('non_plant_objects', float('nan')):12.4f} | "
              f"{cov:7d}/{n}   {useful:3d}/{n}")


BUDGETS = (0.01, 0.02, 0.024, 0.04, 0.08, 0.15, 0.25)


def to_json(rows):
    return [{"percentile": round(p, 2), "val_accept_rate": round(t, 4),
             "far": {k: round(v, 4) for k, v in f.items()},
             "plantdoc_covered": c, "plantdoc_useful": u, "plantdoc_n": n}
            for p, t, f, c, u, n in rows]


def main():
    base = run("frozen baseline", "")
    ft = run("fine-tuned", "finetuned")
    report("frozen baseline", base)
    report("fine-tuned", ft)

    print("\n" + "=" * 74)
    print("EQUAL SAFETY: most useful PlantDoc predictions obtainable within a")
    print("given false-accept budget on unsupported FIELD plants - the")
    print("realistic failure mode, since a user photographs a real plant.")
    print("=" * 74)
    print(f"  {'field FAR budget':>18s} {'baseline useful':>18s} "
          f"{'fine-tuned useful':>19s}   {'baseline/ft valTPR':>20s}")
    equal_safety = []
    for budget in BUDGETS:
        b, f = best_at_field_far(base, budget), best_at_field_far(ft, budget)
        bs = f"{b[4]:d}/{b[5]}" if b else "-"
        fs = f"{f[4]:d}/{f[5]}" if f else "-"
        tp = (f"{b[1]:.3f} / {f[1]:.3f}" if b and f else "-")
        print(f"  {budget:18.3f} {bs:>18s} {fs:>19s}   {tp:>20s}")
        equal_safety.append({
            "field_far_budget": budget,
            "baseline": {"useful": b[4], "n": b[5],
                         "val_accept_rate": round(b[1], 4),
                         "percentile": round(b[0], 2)} if b else None,
            "finetuned": {"useful": f[4], "n": f[5],
                          "val_accept_rate": round(f[1], 4),
                          "percentile": round(f[0], 2)} if f else None,
        })

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.EVAL_DIR / "operating_point_frontier.json"
    dest.write_text(json.dumps({
        "note": "Every row measured, nothing interpolated. PlantDoc figures "
                "are its own test split, never in the training corpus. A "
                "budget falling between two measured rows is answered by the "
                "safer of them.",
        "plantdoc_split": "test",
        "equal_field_safety": equal_safety,
        "curves": {"frozen_baseline": to_json(base), "finetuned": to_json(ft)},
    }, indent=2))
    print(f"\nwrote {dest}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
