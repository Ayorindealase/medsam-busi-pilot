# Test a model on new sample sets

Use `predict` to run **inference only** on new images. It does not retrain, change the pilot split, or require an embedding cache. Use the same sample CSV for pretrained and tuned comparisons. A new folder and CSV can represent each sample set; use a fresh output directory for each run.

MedSAM requires a target box. It cannot automatically locate a lesion. Without reference masks you can inspect predictions, but cannot calculate segmentation accuracy. Supported inputs are 2D RGB/grayscale image files readable by Pillow (PNG/JPEG recommended), not raw DICOM volumes. Export and preprocess other modalities appropriately before using this ultrasound pilot workflow.

## 1. List your images and boxes

Create `samples.csv`:

```csv
id,image,mask,x0,y0,x1,y1,label
case01,images/case01.png,masks/case01.png,40,30,180,140,benign
case02,images/case02.jpg,,25,20,210,170,unknown
```

Paths are relative to `--root` and must stay within that folder. IDs must be unique. Boxes are in **original-image pixels**, `[x0,y0,x1,y1]`, with exclusive maximum coordinates. They must have positive area and fit inside the image. There is one enclosing target box per image. Grayscale inputs are converted to RGB. Masks must match image dimensions; any nonzero pixel is foreground. Multiple mask paths can be separated with `;` and are merged. Missing masks are allowed, but a supplied mask must exist and be valid. Empty reference masks are allowed with manual boxes; no oracle box can be derived from an empty mask.

For annotated benchmarking only, leave all four coordinates blank and add `--oracle-boxes`. Boxes are then derived from the reference-mask union. Reports identify each prompt's source; oracle results are not evidence of automatic lesion detection. Manual boxes take precedence when supplied.

## 2. Run pretrained MedSAM

After installing the project's normal dependencies:

```bash
python -m medsam_busi.cli predict \
  --root data/new_set \
  --samples data/new_set/samples.csv \
  --checkpoint checkpoints/medsam_vit_b.pth \
  --exclude-manifest artifacts/manifest.json \
  --output runs/new_set_baseline \
  --device cuda
```

Use `--device cpu` for a small functional check. Excluding the original pilot manifest protects all its images, including its held-out test set. Repeat `--exclude-manifest` to protect additional sets. Exact decoded-pixel duplicates are rejected even if renamed or re-encoded. This does **not** detect patient overlap, near-duplicates, or pretraining exposure. Without an exclusion manifest, overlap with prior experiments is unknown and the report records no exclusions.

## 3. Run your fine-tuned decoder

```bash
python -m medsam_busi.cli predict \
  --root data/new_set \
  --samples data/new_set/samples.csv \
  --checkpoint checkpoints/medsam_vit_b.pth \
  --decoder runs/train/best_decoder.pt \
  --training-manifest artifacts/manifest.json \
  --exclude-manifest artifacts/manifest.json \
  --output runs/new_set_tuned \
  --device cuda
```

`--training-manifest` must be the **exact manifest used to train that decoder**. The command checks its hash, the original MedSAM checkpoint hash and preprocessing version, while allowing a different evaluation sample set. Every image in this training manifest is automatically excluded. For the recorded smoke decoder, use its smoke manifest, not the full pilot manifest; separately exclude the full pilot manifest as above. Use the original `evaluate` command for the pilot's own test split.

## 4. Review and compare

Each successful run writes:

- `predictions/`: original-resolution binary PNG masks.
- `previews/` and `index.html`: image overlays, with green prediction, blue reference when provided, and yellow box. Open `index.html` locally; keep the previews folder beside it. The PNG previews can also be displayed in Colab.
- `metrics.json` and `per_image.csv`: Dice/IoU for annotated samples only, plus total and scored counts. An unannotated set has no aggregate accuracy score.
- `samples.json` and `run.json`: exact input paths, file/pixel hashes, boxes, prompt sources, checkpoint hashes, exclusions and environment. A failed/interrupted run retains `status: started`; choose a fresh output directory to rerun.

For matching annotated baseline and tuned runs:

```bash
python -m medsam_busi.cli compare \
  --baseline-path runs/new_set_baseline/metrics.json \
  --tuned-path runs/new_set_tuned/metrics.json \
  --output runs/new_set_comparison.json
```

Comparison checks matching samples, input hashes, prompt protocol and threshold. Only the common annotated samples are scored. It rejects differing protocols and sets with no scored samples. Do not tune hyperparameters on a set and then call it an independent test. Six good-looking masks, or a small average increase, do not establish generalization. Keep each sample set and its intended use fixed before running comparisons.

## Colab

The pilot notebook ends with an optional **Test a new sample set** section. Edit its paths and choose whether to supply a decoder. It works after setup and Drive mounting; you do not need to run all pilot training cells first. Model downloads must already exist. The final cell displays saved previews and the scored/total counts.

## Implementation verification — November 30, 2026

The local Python 3.11 test suite passed **22 tests**, including new-sample parsing, invalid boxes, missing/oracle prompts, duplicate/excluded pixels, mismatched masks, input tampering, decoder provenance, labelled/unlabelled inference, output dimensions and baseline/tuned comparison.

A real CPU functional check also ran pretrained MedSAM and the existing one-epoch smoke decoder on BUSI `benign (1)` and `malignant (1)`. Both images were selected outside every record of the original 300-image manifest, and that manifest was passed as an exclusion list. Reference-mask-derived boxes were used. Baseline mean Dice/IoU were **0.933299 / 0.875397**; tuned means were **0.930051 / 0.869990**. Thus the small tuned change was negative. This is a two-image implementation check, not a generalization study or final pilot evaluation. Patient and pretraining overlap remain unknown. Local reports and masks are saved under `runs/new-samples-verification-2026-11-30/` and are intentionally excluded from Git.
