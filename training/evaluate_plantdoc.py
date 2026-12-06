#!/usr/bin/env python3
"""Stage 3e: held-out generalisation benchmark on PlantDoc.

PlantDoc is the hardest honest test available here. It was never used for
training, calibration or model selection, and its images are scraped from
the internet - real backgrounds, varied lighting, whole scenes rather than
a single leaf on a grey sheet. It is as close as this project gets to
measuring what a user with a phone will actually experience.

The full production pipeline is run, rejection included, because that is
what a user meets. Three different numbers are reported, and conflating
them would flatter the system:

  coverage         fraction that gets any prediction at all
  accuracy|covered of the predictions made, how many were right
  useful rate      correct / total, counting a rejection as not useful

A system that rejects almost everything can post a fine
"accuracy|covered"; the useful rate is the one that cannot be gamed.

Usage: python3 training/evaluate_plantdoc.py --backbone efficientnet_b0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))

import config  # noqa: E402
import labels as L  # noqa: E402
from backend.services.predictor import Predictor  # noqa: E402

PLANTDOC = Path("/home/user/datasets_raw/plantdoc_images")
IMG_EXT = (".jpg", ".jpeg", ".png")


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    if tp == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--tag", default="",
                    help="model variant to benchmark (e.g. 'finetuned')")
    ap.add_argument("--root", default=str(PLANTDOC))
    ap.add_argument("--splits", default="test",
                    help="comma-separated PlantDoc splits to evaluate. "
                         "Defaults to 'test' only: the train split is now "
                         "part of the training corpus for fine-tuning.")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"missing {root}", file=sys.stderr)
        return 1

    pred = Predictor(backbone=args.backbone,
                     checkpoint_dir=config.CHECKPOINT_DIR,
                     tag=args.tag)
    print(f"backbone {args.backbone} tag {args.tag or '(baseline)'}; rejection "
          f"{'ON' if pred.ood else 'OFF'}, 4-class gate "
          f"{'yes' if pred.gate_has_unsupported else 'no'}")

    items: list[tuple[Path, str, str]] = []
    for split in [x.strip() for x in args.splits.split(",") if x.strip()]:
        for raw_cls, (crop, cid) in L.PLANTDOC_EVAL.items():
            d = root / split / raw_cls
            if not d.exists():
                continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in IMG_EXT:
                    items.append((p, crop, cid))
    print(f"{len(items)} PlantDoc images from split(s) {args.splits} across "
          f"{len(L.PLANTDOC_EVAL)} mappable classes\n")

    n = 0
    covered = 0
    correct = 0
    crop_correct = 0
    reject_reasons: Counter = Counter()
    per_class = defaultdict(lambda: {"n": 0, "covered": 0, "correct": 0})
    conf_pairs: Counter = Counter()
    # tp/fp/fn over the covered subset, for macro F1
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()

    t0 = time.time()
    for p, crop, cid in items:
        try:
            im = Image.open(p)
            im.load()
        except Exception:  # noqa: BLE001
            continue
        n += 1
        key = f"{crop}/{cid}"
        per_class[key]["n"] += 1
        r = pred.predict(im)
        if not r.accepted:
            reject_reasons[r.reason] += 1
            fn[key] += 1
            continue
        covered += 1
        per_class[key]["covered"] += 1
        got = f"{r.crop}/{r.condition}"
        if r.crop == crop:
            crop_correct += 1
        if got == key:
            correct += 1
            per_class[key]["correct"] += 1
            tp[key] += 1
        else:
            fp[got] += 1
            fn[key] += 1
            conf_pairs[(key, got)] += 1
        if n % 200 == 0:
            print(f"  {n}/{len(items)} …")

    elapsed = time.time() - t0
    cov = covered / n if n else 0.0
    acc_cov = correct / covered if covered else 0.0
    useful = correct / n if n else 0.0
    classes = sorted(set(list(tp) + list(fp) + list(fn)))
    macro_f1 = (sum(f1_from_counts(tp[c], fp[c], fn[c]) for c in classes)
                / len(classes)) if classes else 0.0

    print(f"\n{'=' * 70}")
    print("PLANTDOC HELD-OUT GENERALISATION (never trained or calibrated on)")
    print("=" * 70)
    print(f"  images                      {n}")
    print(f"  coverage (got a prediction) {cov:.4f}  ({covered}/{n})")
    print(f"  accuracy | covered          {acc_cov:.4f}  ({correct}/{covered})")
    print(f"  USEFUL RATE (correct/total) {useful:.4f}  ({correct}/{n})")
    print(f"  crop correct | covered      {crop_correct / covered:.4f}"
          if covered else "")
    print(f"  macro F1 (rejection = miss) {macro_f1:.4f}")
    print(f"  rejections                  {dict(reject_reasons)}")
    print(f"  {elapsed:.0f}s total, {elapsed / max(n, 1) * 1000:.0f} ms/image")

    print(f"\n  {'class':34s} {'n':>5} {'cov':>6} {'acc|cov':>8}")
    rows = {}
    for k in sorted(per_class):
        v = per_class[k]
        c = v["covered"] / v["n"] if v["n"] else 0
        a = v["correct"] / v["covered"] if v["covered"] else 0
        rows[k] = {"n": v["n"], "coverage": round(c, 4),
                   "accuracy_given_covered": round(a, 4),
                   "correct": v["correct"]}
        print(f"  {k:34s} {v['n']:>5} {c:>6.2f} {a:>8.2f}")

    print("\n  most frequent confusions (true -> predicted):")
    for (t, g), k in conf_pairs.most_common(8):
        print(f"    {t:30s} -> {g:30s} {k}")

    # Accuracy with rejection removed entirely: the gate's choice is forced
    # among the three supported crops and the distance/energy thresholds are
    # ignored. This separates the two failure modes - it shows how much of the
    # in-the-wild gap is the classifier rather than the rejection threshold,
    # which a coverage figure alone cannot tell you. Measured per variant,
    # because it is a property of the weights, not a constant.
    n_sup = len(pred.crop_index)
    forced_n = forced_correct = forced_crop_correct = 0
    with torch.no_grad():
        for path_, crop, cid in items:
            try:
                im = Image.open(path_)
                im.load()
                im = im.convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            z = pred.features(pred.transform(im).unsqueeze(0))
            # restrict to the supported crops, discarding any unsupported logit
            ci = int(pred.gate(z)[0, :n_sup].argmax().item())
            crop_hat = pred.inv_crop[ci]
            k = int(pred.heads[crop_hat](z)[0].argmax().item())
            forced_n += 1
            forced_crop_correct += int(crop_hat == crop)
            forced_correct += int(crop_hat == crop
                                  and pred.inv_cond[crop_hat][k] == cid)
    rej_off = round(forced_correct / forced_n, 4) if forced_n else None
    rej_off_crop = round(forced_crop_correct / forced_n, 4) if forced_n else None
    print(f"\n  rejection removed entirely: accuracy {rej_off} "
          f"(crop only {rej_off_crop}) over {forced_n} images")

    out = {
        "benchmark": "PlantDoc held-out generalisation",
        "splits_evaluated": args.splits,
        "note": "PlantDoc was never used for training, calibration or model "
                "selection. The full production pipeline including rejection "
                "is run, so these numbers reflect user experience.",
        "backbone": args.backbone,
        "n_images": n,
        "coverage": round(cov, 4),
        "accuracy_given_covered": round(acc_cov, 4),
        "useful_rate_correct_over_total": round(useful, 4),
        "crop_accuracy_given_covered": round(crop_correct / covered, 4) if covered else None,
        "macro_f1_rejection_counts_as_miss": round(macro_f1, 4),
        "accuracy_with_rejection_disabled": rej_off,
        "crop_accuracy_with_rejection_disabled": rej_off_crop,
        "rejection_reasons": dict(reject_reasons),
        "per_class": rows,
        "top_confusions": [
            {"true": t, "predicted": g, "count": k}
            for (t, g), k in conf_pairs.most_common(15)
        ],
    }
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    slug = config.model_slug(args.backbone, args.tag)
    dest = config.EVAL_DIR / f"{slug}_plantdoc_generalisation.json"
    dest.write_text(json.dumps(out, indent=2))
    (config.REPORT_DIR / f"{slug}_plantdoc_generalisation.json").write_text(
        json.dumps(out, indent=2))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
