# SPAI subset evaluation results

Completed on Kaggle on 12 December 2026, seed 42. The released checkpoint was evaluated, not retrained. Kaggle Version 2 is a Quick Save snapshot with output preservation; its displayed 11-second runtime is the snapshot operation, not inference time.

[Kaggle notebook](https://www.kaggle.com/code/raoumairahmed/spai-reproduction-seed-42) | [Saved Kaggle outputs](https://www.kaggle.com/code/raoumairahmed/spai-reproduction-seed-42/output)

## What was evaluated

800 unique images: 200 shared COCO test2017 real images and 200 Synthbuster v1 fake images for each of SD1.4, SDXL and DALL-E 3. Each generator comparison has 200 real and 200 fake images. All paths were selected before downloading using sorted official test CSVs and seed 42. No missing files were substituted. Total selected file size is 914,945,143 bytes (about 914.9 MB, decimal).

The official SPAI transform, classifier, loss and `validate` evaluator were used, including sigmoid conversion and native-resolution patch processing. Feature extraction used chunks of eight patches, full precision and a Tesla T4. Source commit: `8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4`. Checkpoint SHA256: `24159f27d7c8c2cd0cb6c4019189eb89ad0874a0d9d15f8dc9afd39ca9648a55`. PyTorch: `2.11.0+cu130`. No threshold or checkpoint was selected using these test results.

The first download attempt stopped because the COCO hostname had an HTTPS certificate mismatch. The same selected COCO files were then downloaded from the official S3 bucket through `https://s3.amazonaws.com/images.cocodataset.org/test2017/`, with certificate checks enabled. All previously downloaded fakes were reused.

## Native results

| Generator | AUC (95% CI) | Accuracy at 0.5 (95% CI) | Balanced accuracy (95% CI) |
|---|---|---|---|
| SD1.4 | 0.999975 (0.999850-1.000000) | 0.992500 (0.982500-1.000000) | 0.992500 (0.982500-1.000000) |
| SDXL | 0.997400 (0.993774-0.999650) | 0.972500 (0.955000-0.987500) | 0.972500 (0.955000-0.987500) |
| DALLE3 | 0.983850 (0.972825-0.992751) | 0.875000 (0.842500-0.902500) | 0.875000 (0.842500-0.902500) |
| macro_mean | 0.993742 (0.989033-0.997250) | 0.946667 (0.932500-0.959167) | 0.946667 (0.932500-0.959167) |

## JPEG-Q90 control

Every image was decoded to RGB and saved with Pillow JPEG quality 90 and 4:2:0 subsampling, without resizing. The official transform and evaluator were then applied. These are separate perturbed-input results, not the paper's clean-image protocol.

| Generator | AUC (95% CI) | Accuracy at 0.5 (95% CI) | Balanced accuracy (95% CI) |
|---|---|---|---|
| SD1.4 | 0.998800 (0.997100-0.999875) | 0.960000 (0.940000-0.977500) | 0.960000 (0.940000-0.977500) |
| SDXL | 0.987300 (0.979574-0.993726) | 0.942500 (0.920000-0.962500) | 0.942500 (0.920000-0.962500) |
| DALLE3 | 0.968325 (0.952100-0.981776) | 0.905000 (0.875000-0.932500) | 0.905000 (0.875000-0.932500) |
| macro_mean | 0.984808 (0.977550-0.991051) | 0.935833 (0.915000-0.955000) | 0.935833 (0.915000-0.955000) |

Accuracy and balanced accuracy are equal here because each binary comparison contains equal numbers of real and fake images. The macro row averages the three binary comparisons; it is not accuracy on an imbalanced pool of 200 real and 600 fake images.

![ROC curves](roc_curves.png)

## What AUC means

ROC AUC measures score ranking over thresholds. It is the probability that a randomly chosen fake receives a higher fake score than a randomly chosen real, with ties counting half. AUC 0.5 is chance-level ranking; 1.0 is perfect ranking. It does not mean the same percentage of images is classified correctly at threshold 0.5.

For example, native DALL-E 3 has AUC 0.983850 but accuracy 0.875000. Its scores rank most fakes above real images, yet 47 of 200 fakes fall below 0.5; three of 200 real images exceed that threshold. Under JPEG-Q90, DALL-E 3 AUC falls to 0.968325 while accuracy rises to 0.905000: score ranking and the behavior of a fixed threshold can move in different directions. We did not recalibrate the threshold.

Intervals use 2,000 percentile bootstrap replicates, stratified by real/fake class, with seed 42. Each resampled real pool is shared across generators for the macro mean. Intervals describe image sampling uncertainty for this checkpoint, not training randomness or performance on future datasets. Prompt provenance shared between fake generators is not explicitly clustered in this bootstrap.

## Comparison with the paper

| Generator | Our native AUC | Paper Table 1 AUC | Difference (percentage points) | Within +/-0.02 AUC? |
|---|---|---|---|---|
| SD1.4 | 0.999975 | 0.996 | +0.3975 | Yes |
| SDXL | 0.997400 | 0.974 | +2.3400 | No |
| DALLE3 | 0.983850 | 0.902 | +8.1850 | No |

Reference: the supplied SPAI paper, Table 1 (also shown on the [project page](https://mever-team.github.io/spai/)). Paper values are reference columns only, never used as our predictions.

The predeclared tolerance is 0.02 absolute AUC. Native SD1.4 is inside that band; SDXL and DALL-E 3 are outside it. This is not a full reproduction, even for SD1.4: the paper averages AUC over five different real-image sources and uses larger test sets; our real pool is only 200 COCO images and only three generators are covered. Our higher numbers do not show an improvement to SPAI. They can reflect subset difficulty, real-source choice and encoding/resolution confounds. The exact training epoch/version of the released checkpoint is not established by its filename; its SHA256 is recorded. We used current downloaded Synthbuster v1 and COCO bytes, whose hashes are in the manifest, and a newer PyTorch environment than the original setup. These are possible sources of differences, not proven causes.

Do not compare our three-generator mean directly with the paper's 13-generator overall mean. The JPEG-Q90 control additionally changes image encoding, so its paper comparison is even less direct.

## Format and size shortcuts

All 200 real images are JPEG; all 600 fakes are PNG. Format total-variation distance is 1.0 for every generator. SPAI sees decoded pixels rather than filenames, but compression can leave class-correlated spectral traces.

Native real-image widths range from 300 to 640 and heights from 196 to 640. SD1.4 is 512x512. SDXL widths range from 704 to 1728 and heights from 576 to 1408; DALL-E 3 ranges from 1024 to 1792 in each dimension. Pixel-area KS distances versus real are 0.84 (SD1.4), 1.0 (SDXL) and 1.0 (DALL-E 3), indicating large differences.

COCO's JPEG quality estimates range from 80 to 96, with median 96, based on a fit to standard quantization tables. These are estimates, not original encoder settings. PNG images have no JPEG quality. Exact tables and fit errors are retained in the manifest.

The common JPEG control lowers mean AUC from 0.993742 to 0.984808. That shows sensitivity to this processing change, but does not establish how much native performance comes from a format shortcut. The control still retains different earlier JPEG histories and the same resolution distributions. A stronger next check is high-resolution real data with matching resolution distributions, plus a separately labeled common-size/common-encoding diagnostic. Simple resolution-bin matching cannot solve SDXL/DALL-E 3 here because their image areas do not overlap the COCO pool sufficiently. Resizing would alter spectral evidence and must remain a separate experiment.

![Shortcut distributions](shortcut_distributions.png)

## Saved files and checks

- `manifest.csv`: 800 rows with requested metadata, byte sizes, image hashes and JPEG tables.
- `selection.csv`: original fixed selection before downloading.
- `scores.csv`: all 1,600 unaggregated probability scores, with variant and resume fingerprint.
- `metrics.csv` and `metrics.json`: per-generator and macro metrics, confidence intervals and paper reference columns.
- `shortcut_audit.json`, `data_summary.csv`, `confusion_matrices.csv`: data checks and error counts.
- `run.json`, `config.yaml`, `pip-freeze.txt`: checkpoint, seed, environment and config.
- `verification.json`: completed independent verification checks.

Local verification confirmed exact selection agreement, no duplicate paths or byte-identical images, complete variant coverage, finite scores in [0,1], matching resume fingerprint, strict valid JSON, recomputed point metrics, and independently recomputed bootstrap bounds using rank-sum AUC. No model inference was run locally. Raw images and the large checkpoint stay in Kaggle's saved output; they are not copied into this repo's results folder.
