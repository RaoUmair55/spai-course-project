# SPAI code review

Reviewed on 12 December 2026. The starting workspace contained the paper PDF only, with no fork or Git remote. I downloaded the official source into `upstream/` and reviewed commit `8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4`. This review does not verify changes in a separate personal fork.

Sources: [official code](https://github.com/mever-team/spai/tree/8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4), [project page](https://mever-team.github.io/spai/), and `spai-fake-detection.pdf` in this folder (arXiv v2, including the supplement).

## What is included

| Part | Files | What it does |
| --- | --- | --- |
| Inference | `spai/__main__.py`, `infer` command | Loads a detector checkpoint, reads a directory or CSV, writes prediction CSVs. CUDA is required by this command. Directory inputs get dummy labels internally; do not treat their accuracy as a result. |
| Model | `spai/models/sid.py`, `filters.py`, `vision_transformer.py`, `utils.py` | Frequency filtering, frozen ViT features, SRS, SCV, SCA, classifier, native-resolution patch processing and attention export. |
| Detector training | `spai/__main__.py`, `train` command; `configs/spai.yaml` | Binary classification with augmented views, optimizer/scheduler, validation, checkpoint saving and TensorBoard/Neptune logging. MFM backbone stays frozen when initialized from the pretrained model. |
| Frequency pretraining | `spai/main_mfm.py`, `models/mfm.py`, `frequency_loss.py`, `data/data_mfm.py` | MFM code is present, but the pretraining entry point has old imports and expects argparse-style configuration while `config.py` now takes a dictionary. It is not a ready-to-run pretraining recipe. |
| Evaluation | `test` and `infer` commands; `spai/metrics.py` | AUC, average precision, accuracy and loss. Test-time JPEG/WebP, blur, noise, scaling and crop options are in the config/data transforms. |
| Test manifests | `data/*.csv` | 13 generated-image sources and five real-image sources. These are file lists and labels, not the images. |
| Data preparation | `spai/tools/create_dmid_ldm_train_val_csv.py`, `create_synthbuster_csv.py`, `create_dir_csv.py`, `augment_dataset.py`, `reduce_csv_column.py` | Builds CSVs and creates augmented data. `docs/data.md` links the external image datasets. |
| Released weights | Link in upstream README | Final detector checkpoint on Google Drive; expected local path `weights/spai.pth`. Not committed to Git. The separate MFM ViT-B/16 initialization is linked through the MFM project. |
| Extra tools | `spai/onnx.py`, `spai/tsne.py`, CLI export/visualization commands, `tests/` | ONNX helpers, feature plots, attention overlays, model/filter/data tests. Some tests need external files or CUDA. |

## How this relates to the paper

Sections 3.1-3.5 distinguish two stages: real-only masked frequency pretraining, then supervised real/fake detector training with the spectral backbone frozen. The detector is **not** trained only on real images.

The paper's detector setup uses 180k real and 180k generated training images, plus 20k of each for validation (supplement Table 5). It uses 35 epochs, batch 72 and four augmented views. The reported training run takes about 50 hours on an L40S 48 GB GPU. These are paper settings, not measurements from our project.

The Table 1 protocol computes AUC for each generator against each of five real sources, then averages those five AUCs. Do not replace this with one AUC against pooled real sources. The overall score is the mean across the 13 generators. The test set has 1,000 images per source except Midjourney v6.1, which has 631 (supplement Table 6).

## Missing or incomplete parts

1. No image datasets or weights are bundled. Downloads, extraction, path mapping and access to each external dataset still have to be handled. The data guide links Synthbuster, ImageNet, Open Images, COCO, FODB, RAISE and an extra Google Drive archive for Flux/SD3/GigaGAN/MJv6.1.
2. No working, documented end-to-end MFM pretraining recipe or matching pretraining configs are included. Reuse the released MFM initialization for the paper's detector training.
3. The README's CSV command points to `spai/create_dmid_ldm_train_val_csv.py`; the actual file is under `spai/tools/`. Run it as `python -m spai.tools.create_dmid_ldm_train_val_csv` from the repo root.
4. The README's validation augmentation command names a missing `configs/vit_base/...yaml`. Only `configs/spai.yaml` is shipped. The paper uses a fixed, once-augmented validation set for epoch selection; that prepared set and exact random augmentation realization are not bundled.
5. No single runner creates all 65 generator/real-source comparisons and the final Table 1 aggregation. The metric and inference primitives exist, but the experiment orchestration is left to the user.
6. No complete released config/checkpoint collection or runner reproduces every component ablation, hyperparameter sweep, baseline comparison and figure. Some relevant model/config switches and visualization tools exist. The 12 competing detectors are not implemented here; the paper used SIDBench for them.
7. Detector `train --resume` is exposed, but its value is stored as a boolean and the training path does not restore the model/optimizer/scheduler. Checkpoints are saved, but session-safe detector resume needs work before a long Kaggle retrain. The separate old MFM script contains resume logic.
8. No Kaggle notebook, environment lock, seed-42 recipe or complete saved experiment logs are supplied by upstream. The default seed is 0. Detector training seeds Torch/NumPy but leaves Python `random.seed` commented out and enables cuDNN benchmarking.

## Kaggle considerations

- Upstream targets Python 3.11 and old library versions, notably timm 0.4.12 and Albumentations 1.4.14/albucore 0.0.16. Keep Kaggle's matched Torch/torchvision pair and verify imports and one forward pass first.
- `filetype` is imported by the data code but is absent from `requirements.txt`.
- Training's default mixed precision needs NVIDIA Apex. `--amp-opt-level O0` avoids Apex but uses full precision; it is not equivalent to the paper's mixed precision run. The inference smoke test uses full precision and small patch chunks.
- Training and `test` initialize Neptune. `infer` does not create a Neptune run, though the package is still imported. The notebook uses the model directly and saves local CSV/JSON files.
- Keep image resolution and the minimum-patch rule. Reduce the feature-extraction chunk size first if memory is tight. A chunk size is a runtime choice, not a new model architecture.
- Inference on selected website examples only checks the installation, weights and forward pass. These are curated images, may be recompressed, and cannot establish benchmark accuracy.

## One-week scope

1. Run the released model on a few images and save scores and environment details.
2. Obtain a fixed, seed-42 subset of a few official generator manifests and each available real source. Save the selected paths, labels and hashes. Compute generator/source AUCs and their macro means. Clearly label any incomplete subset.
3. Only then try a small detector retrain from the MFM initialization, with fixed augmented validation and working resume. Report the reduced data/epochs and changed batch size. Full ImageNet pretraining and the paper's full training schedule are outside this first notebook.

No paper accuracy or AUC is entered as a result of our run.
