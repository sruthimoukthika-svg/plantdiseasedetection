#!/usr/bin/env python3
"""Stage 3f: end-to-end fine-tuning of the backbone and heads.

Why this exists. The frozen-feature model scored 94.6% on its own test split
but only 24.6% on PlantDoc in-the-wild photographs even with rejection
disabled entirely. No threshold change fixes that - ImageNet features frozen
over mostly-laboratory training data simply do not transfer. The two things
that can are real-world training images and letting the backbone adapt.

What is different from train_model.py:

  * trains on IMAGES, not cached features, so the backbone can move
  * PlantDoc's train split is in the corpus (its test split never is)
  * domain-aware sampling, because the real-world sources are a small
    minority of the corpus and would otherwise be drowned out
  * stronger augmentation aimed at in-the-wild conditions
  * discriminative learning rates: a small one for pretrained backbone
    weights, a larger one for the randomly-initialised heads

Selection is on validation macro F1 of the condition heads, and the test
split is never read here.

Usage:
    python3 training/train_finetune.py --epochs 8
    python3 training/train_finetune.py --epochs 1 --max-steps 60   # pilot
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import dataset as ds  # noqa: E402
import labels as L  # noqa: E402
import models  # noqa: E402

# Sources photographed in the real world. They are the target domain but a
# minority of the corpus, so they are oversampled.
REALWORLD_SOURCES = {"tomato_village", "plantdoc_train"}


def wild_transform(size: int = 224) -> transforms.Compose:
    """Augmentation aimed at the conditions that break the frozen model:
    cluttered backgrounds, odd crops, uneven light, camera blur."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(0.7, 1.4)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomApply([transforms.RandomRotation(30)], p=0.7),
        transforms.RandomApply(
            [transforms.ColorJitter(0.35, 0.35, 0.35, 0.08)], p=0.8),
        transforms.RandomApply(
            [transforms.GaussianBlur(5, sigma=(0.1, 1.8))], p=0.25),
        transforms.RandomApply([transforms.RandomPerspective(0.3, p=1.0)], p=0.25),
        transforms.RandomGrayscale(p=0.03),
        transforms.ToTensor(),
        transforms.Normalize(ds.MEAN, ds.STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
    ])


class JointDataset(Dataset):
    """Yields (image, crop_idx, global_condition_idx, source)."""

    def __init__(self, rows, image_root: Path, crop_index, cond_index,
                 gmap, transform):
        self.rows = rows
        self.root = Path(image_root)
        self.crop_index = crop_index
        self.cond_index = cond_index
        self.gmap = gmap
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(self.root / r.path).convert("RGB")
        ci = self.crop_index[r.crop]
        di = self.cond_index[r.crop][r.condition]
        is_wild = 1 if r.source_dataset in REALWORLD_SOURCES else 0
        return self.transform(im), ci, self.gmap[(ci, di)], di, is_wild


class Joint(nn.Module):
    """Backbone + species gate + per-crop condition heads, all trainable."""

    def __init__(self, backbone: str, crops, conds_per_crop, dropout=0.2):
        super().__init__()
        self.features, self.dim = models.build_backbone(backbone, finetune=True)
        self.species_head = models.LinearHead(self.dim, len(crops), dropout)
        self.condition_heads = nn.ModuleDict({
            c: models.LinearHead(self.dim, n, dropout)
            for c, n in conds_per_crop.items()
        })

    def forward(self, x):
        z = self.features(x)
        return z, self.species_head(z)


def evaluate(model, loader, crop_index, inv_crop, device="cpu"):
    model.eval()
    yc, pc, yd, pd_ = [], [], [], []
    with torch.no_grad():
        wilds = []
        for xb, cb, _gb, db, wb in loader:
            z, sl = model(xb)
            cp = sl.argmax(1)
            yc += cb.tolist()
            pc += cp.tolist()
            # condition predicted by the TRUE crop's head, per-crop batched
            for ci in torch.unique(cb):
                m = cb == ci
                crop = inv_crop[int(ci)]
                dp = model.condition_heads[crop](z[m]).argmax(1)
                yd += db[m].tolist()
                pd_ += dp.tolist()
                wilds += wb[m].tolist()
    return (np.array(yc), np.array(pc), np.array(yd), np.array(pd_),
            np.array(wilds))


def _save(best_state, model, crop_index, cond_index, args, best, history):
    """Persist immediately on improvement. Writing only at the end would mean
    a timeout or an OOM discards every epoch run so far."""
    ck = {
        "backbone": args.backbone,
        "dim": model.dim,
        "crop_index": crop_index,
        "condition_index": cond_index,
        "image_size": ds.IMAGE_SIZE,
        "seed": config.SEED,
        "finetuned": True,
        "backbone_state": best_state["features"],
        "state": {
            "species_head": best_state["species_head"],
            **{f"condition_heads.{c}": v
               for c, v in best_state["condition_heads"].items()},
        },
        "val_selection_score": round(best, 4),
        "selected_on": args.select_on,
        "history": history,
        "args": vars(args),
    }
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.CHECKPOINT_DIR / f"{args.backbone}_{args.out_suffix}.pt"
    tmp = dest.with_suffix(".pt.tmp")
    torch.save(ck, tmp)
    tmp.replace(dest)          # atomic: never leave a half-written checkpoint
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (config.EVAL_DIR / f"{args.backbone}_{args.out_suffix}_training.json").write_text(
        json.dumps({"history": history, "best_val_score": best,
                    "selected_on": args.select_on, "args": vars(args)}, indent=2))
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr-backbone", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--realworld-weight", type=float, default=6.0,
                    help="sampling weight multiplier for real-world sources")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="cap steps per epoch (pilot runs)")
    ap.add_argument("--val-subset", type=int, default=1500)
    ap.add_argument("--select-on", default="wild", choices=["wild", "overall"],
                    help="which validation score picks the checkpoint. "
                         "'wild' targets real-world images, the domain "
                         "fine-tuning exists to fix.")
    ap.add_argument("--out-suffix", default="finetuned")
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    torch.set_num_threads(4)

    prepared = config.DATA_DIR / "prepared"
    rows = ds.load_manifest(prepared / "manifest.csv")
    img_root = prepared / "images"
    crop_index = L.crop_index()
    inv_crop = {v: k for k, v in crop_index.items()}
    cond_index = {c: L.condition_index(c) for c in L.CONDITIONS}
    gmap, _ = {}, None
    for c, ci in sorted(crop_index.items()):
        for cid, k in sorted(cond_index[c].items(), key=lambda kv: kv[1]):
            gmap[(ci, k)] = len(gmap)

    tr = [r for r in rows if r.split == "train"]
    va = [r for r in rows if r.split == "val"]
    rng = np.random.default_rng(config.SEED)
    if args.val_subset and len(va) > args.val_subset:
        wild_rows = [r for r in va if r.source_dataset in REALWORLD_SOURCES]
        lab_rows = [r for r in va if r.source_dataset not in REALWORLD_SOURCES]
        # keep every real-world val image; subsample only the lab majority
        keep_lab = max(0, args.val_subset - len(wild_rows))
        if len(lab_rows) > keep_lab:
            lab_rows = [lab_rows[i] for i in
                        rng.choice(len(lab_rows), keep_lab, replace=False)]
        va = wild_rows + lab_rows

    src_counts = Counter(r.source_dataset for r in tr)
    print(f"train {len(tr)}  val {len(va)}")
    print(f"  sources: {dict(src_counts)}")

    # --- sampling weights: balance classes AND lift the real-world domain
    cls_counts = Counter((r.crop, r.condition) for r in tr)
    weights = []
    for r in tr:
        w = 1.0 / cls_counts[(r.crop, r.condition)]
        if r.source_dataset in REALWORLD_SOURCES:
            w *= args.realworld_weight
        weights.append(w)
    weights_a = np.array(weights, dtype=np.float64)
    exp_rw = weights_a[[i for i, r in enumerate(tr)
                        if r.source_dataset in REALWORLD_SOURCES]].sum() / weights_a.sum()
    raw_rw = sum(1 for r in tr if r.source_dataset in REALWORLD_SOURCES) / len(tr)
    print(f"  real-world share: {raw_rw:.1%} of corpus -> "
          f"{exp_rw:.1%} of sampled batches")

    steps = args.max_steps if args.max_steps else len(tr) // args.batch_size
    sampler = WeightedRandomSampler(
        torch.tensor(weights_a, dtype=torch.double),
        num_samples=steps * args.batch_size, replacement=True)

    dl_tr = DataLoader(
        JointDataset(tr, img_root, crop_index, cond_index, gmap, wild_transform()),
        batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, drop_last=True)
    dl_va = DataLoader(
        JointDataset(va, img_root, crop_index, cond_index, gmap,
                     ds.eval_transform()),
        batch_size=48, shuffle=False, num_workers=args.workers)

    model = Joint(args.backbone, list(crop_index),
                  {c: len(cond_index[c]) for c in crop_index})
    head_params = (list(model.species_head.parameters())
                   + list(model.condition_heads.parameters()))
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=1e-4)
    total_steps = steps * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr_backbone, args.lr_head],
        total_steps=total_steps, pct_start=0.25)

    # class weights per crop, for the condition losses
    cw = {}
    for c, ci in crop_index.items():
        n = len(cond_index[c])
        cnt = np.zeros(n)
        for r in tr:
            if r.crop == c:
                cnt[cond_index[c][r.condition]] += 1
        cnt[cnt == 0] = 1
        w = cnt.sum() / (n * cnt)
        cw[c] = torch.tensor((w / w.mean()).astype(np.float32))
    loss_species = nn.CrossEntropyLoss(label_smoothing=0.05)

    print(f"\n{total_steps} steps ({steps}/epoch x {args.epochs}), "
          f"batch {args.batch_size}")
    best = -1.0
    best_state = None
    history = []
    gstep = 0
    t_start = time.time()

    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        run = 0.0
        for xb, cb, _gb, db, _wb in dl_tr:
            opt.zero_grad()
            z, sl = model(xb)
            loss = loss_species(sl, cb)
            for ci in torch.unique(cb):
                m = cb == ci
                crop = inv_crop[int(ci)]
                loss = loss + nn.functional.cross_entropy(
                    model.condition_heads[crop](z[m]), db[m],
                    weight=cw[crop], label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            run += loss.item()
            gstep += 1
            if gstep % 50 == 0:
                el = time.time() - t0
                print(f"    ep{ep + 1} step {gstep}/{total_steps} "
                      f"loss {run / 50:.3f} "
                      f"({(gstep % steps or steps) * args.batch_size / el:.1f} img/s)")
                run = 0.0

        yc, pc, yd, pd_, wild = evaluate(model, dl_va, crop_index, inv_crop)
        sp_acc = float((yc == pc).mean())
        cond_f1 = f1_score(yd, pd_, average="macro", zero_division=0)
        cond_acc = float((yd == pd_).mean())
        # The val split is ~84% laboratory imagery, so an overall score
        # mostly measures the domain that already worked. Both domains are
        # reported, and selection is on the real-world one - that is the
        # whole point of fine-tuning.
        wm = wild == 1
        lm = ~wm
        wild_acc = float((yd[wm] == pd_[wm]).mean()) if wm.any() else 0.0
        wild_f1 = (f1_score(yd[wm], pd_[wm], average="macro", zero_division=0)
                   if wm.any() else 0.0)
        lab_acc = float((yd[lm] == pd_[lm]).mean()) if lm.any() else 0.0
        history.append({"epoch": ep + 1, "species_acc": round(sp_acc, 4),
                        "cond_macro_f1": round(cond_f1, 4),
                        "cond_acc": round(cond_acc, 4),
                        "wild_cond_acc": round(wild_acc, 4),
                        "wild_cond_macro_f1": round(wild_f1, 4),
                        "lab_cond_acc": round(lab_acc, 4),
                        "n_wild": int(wm.sum()), "n_lab": int(lm.sum()),
                        "minutes": round((time.time() - t0) / 60, 1)})
        print(f"  epoch {ep + 1}/{args.epochs}  species {sp_acc:.4f}  | "
              f"LAB cond acc {lab_acc:.4f}  | WILD cond acc {wild_acc:.4f} "
              f"macroF1 {wild_f1:.4f}  [{(time.time() - t0) / 60:.1f} min]")
        score = wild_f1 if args.select_on == "wild" else cond_f1
        if score > best:
            best = score
            best_state = {
                "features": {k: v.clone() for k, v in model.features.state_dict().items()},
                "species_head": {k: v.clone() for k, v in model.species_head.state_dict().items()},
                "condition_heads": {c: {k: v.clone() for k, v in h.state_dict().items()}
                                    for c, h in model.condition_heads.items()},
            }
            _save(best_state, model, crop_index, cond_index, args, best,
                  history)
            print(f"    new best ({args.select_on} {best:.4f}) - saved to disk")

    dest = (config.CHECKPOINT_DIR / f"{args.backbone}_{args.out_suffix}.pt"
            if best_state is None
            else _save(best_state, model, crop_index, cond_index, args, best,
                       history))
    print(f"\nbest val score ({args.select_on}) {best:.4f}")
    print(f"checkpoint: {dest}")
    print(f"total {(time.time() - t_start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
