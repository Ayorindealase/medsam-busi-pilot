# Recorded local smoke test — November 29, 2026

These are actual recorded results from source commit `e7e73378811f4837fa3f13b74bc9225869ca1611`, run on macOS CPU. They are not results from a completed 300-image experiment or a Colab execution.

The 20 smoke images were selected entirely from the 210-image training partition of the pilot manifest: the first 10 sorted images per class, seven for training and three for internal validation. One epoch was trained on 14 images; six images were used for validation and checkpoint selection. The main pilot validation and test sets were untouched. Both evaluations use ground-truth-derived boxes. Patient independence and pretraining overlap are unverified.

`comparison.json` contains unrounded aggregate results and exploratory paired image-bootstrap intervals. `baseline_per_image.csv` and `tuned_per_image.csv` contain all six matched scores. `history.json`, `training_config.json`, `provenance.json`, the two manifests and `software_checks.json` record the inputs, settings and checks. The bootstrap intervals include zero; the observed changes are not evidence of improved generalization.

The PNGs show annotation alignment and two segmentation examples, one per class (the first internal validation image of each class, selected by manifest order). They are illustrative, not the complete evaluation set. The green contours indicate the reference mask or the respective model prediction.

The included `run_real_smoke.py` records the API calls used after embedding caching. It expects the original local folder layout, the supplied manifests, the downloaded dataset, checkpoint and completed cache; it is not a standalone downloader. Use a fresh output directory when repeating a run.

## Sources

BUSI: Al-Dhabyani et al., [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863). Files were obtained from the [Kaggle mirror](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) after the linked author host returned HTTP 403. The archive SHA-256 is recorded in provenance.json.

MedSAM: Ma et al., [Segment anything in medical images](https://doi.org/10.1038/s41467-024-44824-z). Weights came from the [official repository's download folder](https://drive.google.com/drive/folders/1ETWmi4AiniJeWOt6HAsYgTjYv_fkgzoN); the checkpoint SHA-256 is recorded. No checkpoint, cache, or full dataset is included here.
