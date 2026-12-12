# SPAI course project

The labeled subset evaluation is complete. See [results and paper comparison](results/evaluation/REPORT.md), [raw scores](results/evaluation/scores.csv), and [fixed manifest](results/evaluation/manifest.csv). It covers 200 shared COCO real images and 200 fakes each from SD1.4, SDXL and DALL-E 3, with native and JPEG-Q90 variants. This is a subset evaluation, not a full reproduction of Table 1.

I am reproducing parts of [SPAI (CVPR 2025)](https://mever-team.github.io/spai/) using Kaggle.

The [final project report](PROJECT_REPORT.md) covers the baseline, size and format controls, comparison with the paper, and limitations. Its result tables use our saved scores and metrics.

The [PDF version](output/pdf/PROJECT_REPORT.pdf) is ready for course submission and can be included when uploading this project to GitHub.

Clone with `git clone --recurse-submodules <this-repo-url>` to also get the pinned official SPAI source under `upstream/`.

- `docs/spai-fake-detection.pdf`: paper and supplement.
- `docs/repo-review.md`: what the official repo includes and what is missing.
- `upstream/`: official code at commit `8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4`.
- `notebooks/spai_kaggle.ipynb`: executed Kaggle inference check, including outputs.

Kaggle notebook: https://www.kaggle.com/code/raoumairahmed/spai-reproduction-seed-42

Enable GPU and Internet, then run the notebook from the top. It downloads the official checkpoint and checks 10 images from the project page. Seed is 42. It saves scores, image hashes, checkpoint hash, environment, config, timing and peak allocated GPU memory under `/kaggle/working/spai_results`.

The inference check passed on Kaggle with Python 3.13.16, PyTorch 2.11.0+cu130 and a Tesla T4. The checkpoint loaded with all keys matching. The local notebook contains the measured output and has no error outputs.

Kaggle version 1 completed successfully in 110.2 seconds on GPU T4 x2. The saved output page contains config.yaml, pip-freeze.txt, run.json and smoke_scores.csv under spai_results. This was verified in the in-app browser after the interactive run. The local copy contains the earlier successful interactive outputs; timing differs from the fresh saved run. Its exported Kaggle metadata incorrectly said CPU/Internet off, so that metadata was removed; enable GPU and Internet when importing it.

The initial ten selected examples were only an inference check. The later fixed labeled subset evaluation is documented in `results/evaluation/REPORT.md`. We have not trained SPAI or reproduced the full paper's Table 1. We keep computed scores and do not substitute paper results.

The starting workspace had only the PDF, so this uses the official source rather than a verified personal fork. The source retains its Apache-2.0 license.

The completed size and format controls are in [results/controls/REPORT.md](results/controls/REPORT.md). On the same seed-42 subset, mean AUC changed from 0.993742 on native images to 0.907058 on 512 PNG and 0.938908 on 512 JPEG Q90. Against the earlier original-size JPEG Q90 control (0.984808), the matched JPEG result dropped by 0.045900. This shows sensitivity to the image representation; it does not isolate shortcuts from forensic signals lost through resizing. Raw scores, manifests, metrics and paired bootstrap comparisons are saved with the report. `evaluation/compare_controls.py` repeats the checks from these saved files without GPU inference.

