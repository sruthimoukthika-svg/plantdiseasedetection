# Plant Disease Detection AI

An AI web application that identifies tomato, potato and grape leaves and
predicts their condition. Upload a leaf photograph; the system validates the
image, identifies the plant, predicts the condition with a confidence score,
and **rejects anything it does not support rather than guessing**.

Built on real trained weights — there are no hard-coded or sample predictions
anywhere in the scanning path, and the API refuses to start without a trained
checkpoint.

---

## Measured performance

Two trained variants are in the repository, measured on the identical
5,105-image held-out test split, never used for training or model selection:

| | frozen baseline | fine-tuned |
|---|---|---|
| End-to-end accuracy (22 classes) | **92.13%** | 91.44% |
| End-to-end macro F1 | **90.77%** | 88.17% |
| Species identification accuracy | 98.73% | **99.20%** |
| Inference, batch 1, CPU | 24.0 ms | 23.1 ms |

The frozen variant trains linear heads on cached ImageNet embeddings; the
fine-tuned variant trains the backbone and heads end to end on real-world
imagery. Which one the API serves is set by `PDAI_MODEL_TAG` (see below).
**The baseline is the default.**

### The headline number is misleading on its own

Most training data is standardised laboratory imagery. Real photographs are
much harder, and the gap is far larger than the headline suggests:

| Image source | n | frozen baseline | fine-tuned |
|---|---|---|---|
| PlantVillage (laboratory) | 3,646 | **95.94%** | 94.54% |
| Potato PLD (laboratory) | 633 | 97.47% | **98.10%** |
| Tomato-Village (field photos) | 673 | 79.49% | **79.94%** |
| **PlantDoc (in-the-wild photos)** | 153 | 34.64% | **40.52%** |

If you photograph a leaf outdoors on a phone, the bottom two rows predict your
experience, not the headline. The site states this on its About page rather
than advertising the higher figure.

The in-the-wild difference between variants, +5.9 points on 153 images, is
**not statistically significant** (z 1.06, p 0.29). Do not read it as a
reliable gain.

### Tested on photographs from the open internet

PlantDoc is internet-scraped photography of the same three crops. Its *test*
split is never in the training corpus and is the closest thing here to what a
user with a phone will get. The full production pipeline runs, rejection
included, so these are end-to-end user-experience numbers.

| 105 PlantDoc test images | frozen baseline | fine-tuned |
|---|---|---|
| Given any prediction at all (coverage) | 16.19% | **34.29%** |
| Correct, of those predicted | 47.06% | **63.89%** |
| **Correct overall (useful rate)** | **7.62%** | **21.90%** |

The useful-rate difference here *is* significant (z 2.98, p 0.003). Note that
coverage and accuracy-given-covered rose together, which a threshold change
alone cannot produce — the fine-tuned features separate real-world photographs
of supported crops from everything else better, rather than merely accepting
more.

**On casual in-the-wild photographs this system still mostly declines to
answer.** Four in five such uploads get no usable answer even from the better
variant. That is deliberate, and loosening the threshold is not a fix: see the
frontier below.

### Rejection of unsupported images

False-accept rate at the shipped operating point (accept ~90% of genuine
supported leaves). Lower is better.

| Category | n | frozen baseline | fine-tuned |
|---|---|---|---|
| Random non-plant photographs | 1,500 | **0.00%** | 0.07% |
| Unsupported plants, field photographs | 1,291 | **2.40%** | 7.28% |
| Unsupported leaf species never seen in training | 5,171 | 9.57% | **4.33%** |

The two variants are not ordered: fine-tuning halved false accepts on
unfamiliar lab species and tripled them on unsupported plants photographed in
the field. Training on field and in-the-wild imagery made the model
comfortable with that domain generally, supported species or not.

### Choosing an operating point honestly

Comparing variants at the same accept rate lets one buy usefulness with false
accepts. `training/sweep_operating_points.py` sweeps 81 calibration
percentiles per variant and reports what a user gets at **equal safety**,
budgeting against unsupported field plants — the realistic failure mode, since
a user photographs a real plant. Every row is measured; nothing is
interpolated.

| Field false-accept budget | baseline useful | fine-tuned useful | accept rate base / ft |
|---|---|---|---|
| 1.0% | **6/105** | 4/105 | 0.856 / 0.662 |
| 2.4% (shipped) | 8/105 | 9/105 | 0.891 / 0.756 |
| 4.0% | 8/105 | **15/105** | 0.918 / 0.843 |
| 8.0% | 12/105 | **23/105** | 0.944 / 0.909 |
| 15% | 21/105 | **34/105** | 0.971 / 0.961 |

At the shipped budget the variants are level. From 4% upward the fine-tuned
model roughly doubles useful in-the-wild predictions, but at equal safety it
turns away more genuine uploads. **Neither variant dominates on all three of
safety, acceptance and usefulness**, so the choice is a risk-tolerance
decision, not a measurement one. The full curves are in
`evaluation_results/operating_point_frontier.json`.

The practical consequence, either way: **this works on close-up photographs of
a single leaf filling the frame.** The scanner page says so before you upload.

### Serving a variant

```bash
PDAI_MODEL_TAG=          # frozen baseline (default)
PDAI_MODEL_TAG=finetuned # end-to-end fine-tuned
```

`/api/model-info` reports which variant is loaded and reads its metrics from
that variant's own evaluation artefacts, so the API never advertises numbers
belonging to weights it is not running.

---

## Architecture

```
frontend/   Next.js 15 + TypeScript + Tailwind  (Home, Scanner, Plants, About)
backend/    FastAPI inference service
training/   dataset inspection, preparation, training, evaluation, calibration
datasets/   prepared corpus and OOD sets        (gitignored)
checkpoints/ trained weights                     (gitignored)
evaluation_results/ measured metrics
```

**Hierarchical classification.** A species gate decides tomato / potato /
grape / **unsupported**, then one condition head per crop predicts the
condition using only that crop's classes. This makes it structurally
impossible to suggest a grape disease for a potato leaf.

**The backbone is frozen.** With no GPU available, features are cached once and
the linear heads train in minutes rather than hours. Pass `--finetune` to
unfreeze for a GPU run.

**Three independent rejection layers**, because a closed-set classifier returns
some class for every input and a high softmax score is not evidence an image is
supported:

1. Model-free checks — sharpness (Laplacian variance) and vegetation fraction
2. The gate's explicit `unsupported` class, trained by outlier exposure
3. Mahalanobis distance to class-conditional Gaussians + free energy, calibrated
   on validation data

Max-softmax is deliberately never used as the rejection signal.

---

## Setup

Requires Python 3.13 and Node 22.

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r backend/requirements.txt
```

```bash
cd frontend && npm install
```

### Datasets

Datasets are **not** committed. Two need a Kaggle API key
(`~/.kaggle/kaggle.json`):

```bash
mkdir -p ~/datasets_raw && cd ~/datasets_raw
curl -L -o plantvillage.zip "https://www.kaggle.com/api/v1/datasets/download/abdallahalidev/plantvillage-dataset"
curl -L -o pld.zip "https://www.kaggle.com/api/v1/datasets/download/rizwan123456789/potato-disease-leaf-datasetpld"
```

```bash
git clone --filter=blob:none --sparse --depth 1 https://github.com/mamta-joshi-gehlot/Tomato-Village ~/datasets_raw/tv_images
```

Note: the commonly-cited slug `rizwan123456789/potato-disease-leaf-dataset`
does **not** exist (404). The real dataset has a `pld` suffix.

### Train

```bash
python3 training/inspect_datasets.py
```

```bash
python3 training/prepare_data.py
```

```bash
python3 training/extract_features.py --backbone efficientnet_b0 --aug 3
```

```bash
python3 training/train_model.py --backbone efficientnet_b0
```

```bash
python3 training/evaluate_model.py --backbone efficientnet_b0
```

```bash
python3 training/build_exposure_sets.py --per-species 1200
```

```bash
python3 training/train_rejector.py --backbone efficientnet_b0 --target-tpr 0.90
```

On 4 CPU cores: feature extraction ~30 min, head training ~4 min.

### Run

```bash
python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```bash
cd frontend && NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

The site is then at `http://localhost:3000`.

### Test

```bash
python3 tests/test_api_e2e.py 60
```

---

## Configuration

All configuration is by environment variable; see `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `PDAI_BACKBONE` | `efficientnet_b0` | Which trained model to serve |
| `PDAI_MODEL_DIR` | `./checkpoints` | Where weights are loaded from |
| `PDAI_MAX_UPLOAD_BYTES` | `10485760` | Upload size limit |
| `PDAI_ALLOWED_ORIGINS` | `localhost:3000,127.0.0.1:3000` | CORS origins — **both are needed**; they are distinct origins to a browser |
| `PDAI_PERSIST_UPLOADS` | `false` | Uploads are processed in memory and discarded |

---

## Datasets

| Dataset | Role |
|---|---|
| [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) | Primary training data, all three crops |
| [Tomato-Village](https://github.com/mamta-joshi-gehlot/Tomato-Village) | Real-world tomato; source of pest and deficiency classes |
| [Potato Disease Leaf (PLD)](https://www.kaggle.com/datasets/rizwan123456789/potato-disease-leaf-datasetpld) | Independent potato data; healthy-leaf images |
| [AgML Potato](https://huggingface.co/datasets/Project-AgML/potato_leaf_disease_classification) | Evaluation only — pathogen-group labels |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | Evaluation only — generalisation and rejection |
| [Grape augmented](https://huggingface.co/datasets/adamkatchee/grape-leaf-disease-augmented-dataset) | **Excluded** — see below |

Each dataset was inspected before use; see
[`training/reports/dataset_report.md`](training/reports/dataset_report.md).
Findings that changed the design:

- **The grape dataset was excluded.** All 18,054 of its filenames carry
  PlantVillage's UUID prefix and reduce to 4,062 unique source images —
  exactly PlantVillage's grape count. 33% of those sources appear in **both**
  its train and test directories.
- **AgML's labels are pathogen groups, not diseases.** `Phytopthora` maps to
  late blight, but `Fungi` is a superset *containing* early blight and cannot
  be mapped onto it. Held out for evaluation instead.
- **PLD is genuinely independent** of PlantVillage — 0 exact and 0 near
  perceptual-hash matches across all 4,072 × 2,152 potato images — and supplies
  1,020 healthy potato images against PlantVillage's 152.
- **Four of Tomato-Village's eight classes are not diseases** (one pest, three
  nutrient deficiencies), so the system reports a *condition*, with a `kind`
  field, rather than a disease.

### Leakage control

Splits are assigned per **duplicate group**, not per image. Near-duplicates are
found by perceptual hash and then **verified at pixel level** — dHash alone
false-positived badly here, since PlantVillage leaves sit on uniform
backgrounds: 1,725 hash candidates reduced to 115 real duplicates, rejecting
1,610 collisions. Verified: **0 duplicate groups span splits.**

---

## Accessibility

Audited with axe-core (WCAG 2.0/2.1 A and AA, plus best-practice rules)
across all four pages and both scanner states — accepted result and the
enlarge modal. **0 violations.**

```bash
cd frontend && node scripts/a11y-audit.js
```

Verified beyond what axe can check: Escape closes the enlarge dialog, focus
moves into it on open and returns to the opening control on close, Tab is
contained while it is open, scan results are announced through a polite live
region, the skip link works, every control is keyboard reachable in a sensible
order, and `prefers-reduced-motion` disables all animation.

Two contrast defects were found and fixed: the muted text colour was 2.85:1
(below the 4.5:1 minimum) and the homepage step numbers were 2.92:1.

```bash
cd frontend && node scripts/e2e-smoke.js   # 18 functional checks
```

## Limitations

- **Declines to answer on most in-the-wild photographs.** Coverage on PlantDoc's
  held-out test split is 16% (baseline) or 34% (fine-tuned); useful rate is 7.6%
  or 21.9%. Built for close-up single-leaf shots.
- In-the-wild classification accuracy is 34.6% (baseline) / 40.5% (fine-tuned)
  with rejection disabled, so the gap is the classifier, not the threshold.
  Fine-tuning on real-world imagery narrowed it; it did not close it.
- Substantially weaker on field photographs than laboratory images (79.5% vs 95.9%).
- Rejecting plants never seen in training is the weakest component: 9.57%
  false-accept on unfamiliar lab species (baseline) and 7.28% on unsupported
  field plants (fine-tuned). The two variants fail differently; neither is
  uniformly safer.
- Only tomato, potato and grape are supported.
- `tomato/potassium_deficiency` has 11 test images; its per-class score is not statistically meaningful.
- Confidence scores are uncalibrated and read optimistically. Confidence is the
  model's score for a class, **not** the probability the plant has the condition.
- The model sees one leaf in isolation — not the whole plant, conditions or history.

**This is an experimental research tool, not a diagnosis service.** Do not make
treatment, spraying or crop-destruction decisions from its output.
