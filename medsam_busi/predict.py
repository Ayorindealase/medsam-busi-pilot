"""Inference on independent CSV sample sets, without changing the pilot split."""
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import sha256, preprocess, scale_box, box_from_mask
from .experiment import PREPROCESS_VERSION, environment, write_json
from .metrics import overlap
from .model import load_model, decode, resize_logits


def _path(root, name):
    path = (root / name).resolve()
    if not name or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Expected an existing file inside sample root: {name}")
    return path


def read_samples(root, samples, oracle_boxes=False, excluded=()):
    """Validate all samples before loading a model or writing output."""
    root = Path(root).resolve()
    with Path(samples).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "image"}.issubset(reader.fieldnames or []):
            raise ValueError("Samples CSV requires id,image columns")
        records = list(reader)
    if not records:
        raise ValueError("Samples CSV is empty")
    seen_ids, seen_pixels, rows = set(), set(), []
    for record in records:
        ident = (record.get("id") or "").strip()
        if not ident or ident in seen_ids:
            raise ValueError("Sample IDs must be nonempty and unique")
        seen_ids.add(ident)
        image_path = _path(root, record.get("image", ""))
        with Image.open(image_path) as source:
            image = np.array(source.convert("RGB"))
        fingerprint = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if fingerprint in seen_pixels or fingerprint in excluded:
            raise ValueError(f"Duplicate or excluded image pixels: {ident}")
        seen_pixels.add(fingerprint)
        mask, hashes = None, {record["image"]: sha256(image_path)}
        mask_names = [v.strip() for v in (record.get("mask") or "").split(";") if v.strip()]
        for name in mask_names:
            path = _path(root, name)
            with Image.open(path) as source:
                part = np.array(source.convert("L")) > 0
            if part.shape != image.shape[:2]:
                raise ValueError(f"Mask/image dimensions differ: {ident}")
            mask = part if mask is None else mask | part
            hashes[name] = sha256(path)
        coords = [(record.get(key) or "").strip() for key in ("x0", "y0", "x1", "y1")]
        if all(coords):
            box = np.array([float(v) for v in coords], dtype=np.float32)
            prompt = "manual_box"
        elif any(coords):
            raise ValueError(f"Supply all four box coordinates: {ident}")
        elif oracle_boxes and mask is not None:
            box = box_from_mask(mask)
            prompt = "oracle_mask_union_box"
        else:
            raise ValueError(f"Missing box: {ident}; supply coordinates or explicitly use --oracle-boxes with masks")
        h, w = image.shape[:2]
        x0, y0, x1, y1 = box
        if not np.isfinite(box).all() or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"Box outside image or degenerate: {ident}")
        rows.append({"id": ident, "label": record.get("label") or "unlabelled", "image": record["image"],
                     "masks": mask_names, "sha256": hashes, "pixel_sha256": fingerprint,
                     "box": box.tolist(), "prompt": prompt, "shape": [h, w]})
    return rows


def _read_verified(root, row):
    for name, digest in row["sha256"].items():
        if sha256(Path(root) / name) != digest:
            raise ValueError(f"Sample changed during inference: {name}")
    with Image.open(Path(root) / row["image"]) as source:
        image = np.array(source.convert("RGB"))
    mask = None
    for name in row["masks"]:
        with Image.open(Path(root) / name) as source:
            part = np.array(source.convert("L")) > 0
        mask = part if mask is None else mask | part
    return image, mask


def _preview(image, prediction, target, box, destination):
    # Scientific overlay: blue reference boundary, green predicted boundary, yellow prompt.
    pixels = image.copy()
    for mask, color in ((target, (47, 83, 120)), (prediction, (157, 184, 92))):
        if mask is None:
            continue
        padded = np.pad(mask, 1)
        interior = (padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
        pixels[mask & ~interior] = color
    preview = Image.fromarray(pixels)
    ImageDraw.Draw(preview).rectangle([box[0], box[1], max(box[0], box[2]-1), max(box[1], box[3]-1)], outline=(240, 200, 60), width=1)
    preview.save(destination)


def predict(root, samples, checkpoint, output, device="cuda", decoder=None,
            training_manifest=None, exclude_manifest=None, oracle_boxes=False):
    checkpoint_hash = sha256(checkpoint)
    state = None
    if decoder:
        if not training_manifest:
            raise ValueError("A tuned decoder requires --training-manifest from its training run")
        state = torch.load(decoder, map_location="cpu", weights_only=True)
        identity = state["identity"]
        if (identity["checkpoint_sha256"] != checkpoint_hash or identity["preprocess"] != PREPROCESS_VERSION
                or identity["manifest_sha256"] != sha256(training_manifest)):
            raise ValueError("Decoder checkpoint/training manifest/preprocessing provenance differs")
    manifests = list(exclude_manifest or [])
    if training_manifest:
        manifests.append(training_manifest)
    excluded = set()
    for path in manifests:
        excluded.update(r["pixel_sha256"] for r in json.loads(Path(path).read_text())["records"])
    rows = read_samples(root, samples, oracle_boxes, excluded)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory; existing runs are never overwritten")
    model = load_model(checkpoint, device)
    if state is not None:
        model.mask_decoder.load_state_dict(state["decoder"], strict=True)
    model.eval()
    output.mkdir(parents=True)
    for folder in ("predictions", "previews"):
        (output / folder).mkdir()
    identity = {"samples_sha256": sha256(samples), "records_sha256": hashlib.sha256(
        json.dumps(rows, sort_keys=True).encode()).hexdigest(), "checkpoint_sha256": checkpoint_hash,
        "preprocess": PREPROCESS_VERSION}
    write_json(output / "samples.json", {"records": rows})
    write_json(output / "run.json", {"identity": identity, "device": device,
        "decoder_sha256": sha256(decoder) if decoder else None,
        "training_manifest_sha256": sha256(training_manifest) if training_manifest else None,
        "excluded_manifests": [{"path": str(p), "sha256": sha256(p)} for p in manifests],
        "environment": environment(), "status": "started"})
    scored, predictions, cards = [], [], []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            image, target = _read_verified(root, row)
            embedding = model.image_encoder(torch.from_numpy(preprocess(image))[None].to(device))
            box = torch.from_numpy(scale_box(row["box"], row["shape"]))[None].to(device)
            probability = resize_logits(decode(model, embedding, box).sigmoid(), row["shape"])[0, 0].cpu().numpy()
            if not np.isfinite(probability).all():
                raise ValueError(f"Nonfinite prediction: {row['id']}")
            prediction = probability > .5
            filename = f"{index:05d}.png"
            Image.fromarray(prediction.astype(np.uint8)*255).save(output / "predictions" / filename)
            _preview(image, prediction, target, row["box"], output / "previews" / filename)
            result = {"id": row["id"], "label": row["label"], "prediction": f"predictions/{filename}",
                      "preview": f"previews/{filename}", "prompt": row["prompt"]}
            if target is not None:
                result.update(overlap(prediction, target))
                scored.append({k: result[k] for k in ("id", "label", "dice", "iou")})
            predictions.append(result)
            score = f"Dice {result['dice']:.4f} · IoU {result['iou']:.4f}" if target is not None else "No reference mask: unscored"
            cards.append(f'<figure><img src="previews/{filename}"><figcaption>{html.escape(row["id"])} — {score}</figcaption></figure>')
            print(f"Predicted {index+1}/{len(rows)}: {row['id']}", flush=True)
    summary = {"all": {"n": len(scored), **{key: float(np.mean([r[key] for r in scored])) for key in ("dice", "iou")}}} if scored else None
    report = {"identity": identity, "split": "external", "prompt": "explicit_per_sample_xyxy_exclusive_v1",
              "threshold": .5, "decoder_sha256": sha256(decoder) if decoder else None,
              "n_total": len(rows), "n_scored": len(scored), "summary": summary, "per_image": scored,
              "predictions": predictions, "environment": environment(),
              "limitation": "Scores cover annotated images only. Exact-pixel exclusion does not establish patient independence or exclude pretraining overlap."}
    write_json(output / "metrics.json", report)
    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "label", "dice", "iou"])
        writer.writeheader(); writer.writerows(scored)
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>New sample predictions</title>'
        '<style>body{font-family:sans-serif;margin:2rem}figure{display:inline-block;vertical-align:top;width:420px;margin:1rem}img{max-width:100%}</style>'
        '<h1>New sample predictions</h1><p>Green: prediction · Blue: reference (if supplied) · Yellow: box prompt. '
        'Visual plausibility alone does not establish accuracy. Scores apply only to annotated images.</p>' + ''.join(cards), encoding="utf-8")
    run = json.loads((output / "run.json").read_text()); run["status"] = "complete"
    write_json(output / "run.json", run)
    return report
