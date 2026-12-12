# SPAI image detection: a subset evaluation

## Aim

This project evaluates the released model from *Any-Resolution AI-Generated Image Detection by Spectral Learning* (SPAI, CVPR 2025). I first checked that inference worked on Kaggle, then evaluated a fixed labeled subset. I also checked whether differences in file format and image size could affect the results.

This is a checkpoint evaluation and robustness study. I did not train the model or reproduce the full paper benchmark. All results labeled as ours below come from our saved image scores. Paper values are shown separately as references.

## Method

SPAI uses spectral information to detect generated images. The paper describes masked frequency pretraining followed by detector training with a frozen spectral backbone. The official code includes detector inference, training, evaluation helpers and dataset manifests. The datasets and checkpoint have to be downloaded separately. A more detailed code review is in [docs/repo-review.md](docs/repo-review.md).

I used the released checkpoint, the official model, evaluation transform and scoring code. Inference ran on a Kaggle Tesla T4 with PyTorch 2.11.0+cu130, full precision and feature extraction in chunks of eight patches. The seed was 42. I kept the same checkpoint and model config for every experiment, and used threshold 0.5 without tuning it on the test images.

The source commit was `8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4`. The checkpoint SHA256 was `24159f27d7c8c2cd0cb6c4019189eb89ad0874a0d9d15f8dc9afd39ca9648a55`.

## Test data

The subset contained 800 images:

| Source | Class | Generator | Images |
|---|---|---|---:|
| COCO test2017 | Real | - | 200 |
| Synthbuster v1 | Fake | SD1.4 | 200 |
| Synthbuster v1 | Fake | SDXL | 200 |
| Synthbuster v1 | Fake | DALL-E 3 | 200 |

Images were selected from the official test manifests, sorted before sampling with seed 42. The selection was fixed before downloading, and no missing images were replaced. Each generator was evaluated against the same 200 real images. Thus, each binary comparison contained 400 images; the real pool was shared rather than counted as 600 different real images.

Synthbuster v1 is distributed under CC BY-NC-SA 4.0. COCO images retain their original Flickr terms. Raw images and the checkpoint were kept on Kaggle. Paths, labels, dimensions, formats and hashes are saved in the repo.

## Experiments and metrics

I evaluated four input versions using the same images:

| Version | Processing before the official transform |
|---|---|
| Native baseline | Original files and dimensions |
| Original-size JPEG Q90 | Convert to RGB and encode as JPEG quality 90, 4:2:0 subsampling, without resizing |
| 512 PNG | Convert to RGB, resize with bicubic interpolation while keeping aspect ratio, center crop to 512x512, save as PNG |
| 512 JPEG Q90 | The same 512x512 crop, saved as JPEG quality 90 with 4:2:0 subsampling |

All controlled images had the required final size and format. The controlled JPEG files also had identical quantization tables. There were 800 scores per version, or 3,200 scores in total. Scores were saved per image with resume checks.

AUC measures how often a fake gets a higher fake score than a real image, with ties counting as one half. AUC 0.5 means chance ranking and 1 means perfect ranking. AUC is not the percentage classified correctly at threshold 0.5. Accuracy measures correct predictions at that threshold; balanced accuracy averages the real and fake recall.

Confidence intervals use 2,000 image bootstrap samples with seed 42, resampling real and fake classes separately. The real sample is shared across generators. Comparisons between versions use paired sampling: the same image indices are selected in both versions.

## Results

AUC for each input version:

| Generator | Native | Original-size JPEG Q90 | 512 PNG | 512 JPEG Q90 |
|---|---:|---:|---:|---:|
| SD1.4 | 0.999975 | 0.998800 | 0.994525 | 0.990800 |
| SDXL | 0.997400 | 0.987300 | 0.937000 | 0.957450 |
| DALL-E 3 | 0.983850 | 0.968325 | 0.789650 | 0.868475 |
| Mean | 0.993742 | 0.984808 | 0.907058 | 0.938908 |

Mean AUC with 95% confidence intervals:

| Version | Mean AUC | 95% CI |
|---|---:|---|
| Native | 0.993742 | 0.989033-0.997250 |
| Original-size JPEG Q90 | 0.984808 | 0.977550-0.991051 |
| 512 PNG | 0.907058 | 0.884178-0.926744 |
| 512 JPEG Q90 | 0.938908 | 0.921111-0.955151 |

Accuracy at threshold 0.5 (also equal to balanced accuracy here):

| Generator | Native | Original-size JPEG Q90 | 512 PNG | 512 JPEG Q90 |
|---|---:|---:|---:|---:|
| SD1.4 | 0.992500 | 0.960000 | 0.940000 | 0.910000 |
| SDXL | 0.972500 | 0.942500 | 0.865000 | 0.897500 |
| DALL-E 3 | 0.875000 | 0.905000 | 0.660000 | 0.797500 |
| Mean | 0.946667 | 0.935833 | 0.821667 | 0.868333 |

The native baseline had very high AUC for all three generators. DALL-E 3 was the hardest generator, especially after resizing. The mean is the average of the three generator comparisons, not a single AUC or accuracy over the imbalanced pool of 200 real and 600 fake images. Accuracy and balanced accuracy are equal within each comparison because the two classes have equal sizes.

For example, native DALL-E 3 had AUC 0.983850 but accuracy 0.875000. Its scores ranked most fakes above real images, but the fixed threshold still missed 47 of 200 fakes and incorrectly flagged three of 200 real images. I did not adjust the threshold afterward.

## Effect of size and format

The original data had clear differences: every real image was JPEG and every fake was PNG. Real-image widths were 300-640 pixels and heights were 196-640. SD1.4 images were 512x512, while SDXL and DALL-E 3 images were larger than the real pool in pixel area. Estimated COCO JPEG quality ranged from 80 to 96, with median 96; these are estimates from quantization tables rather than known encoder settings.

Compared with native inputs, mean AUC fell by 8.6683 percentage points for 512 PNG and 5.4833 points for 512 JPEG Q90. Their paired 95% intervals were [-10.6818, -6.9468] and [-7.1701, -3.9978] percentage points.

The comparison between the two JPEG Q90 versions keeps final encoding settings the same. Matching size reduced mean AUC from 0.984808 to 0.938908, a change of -4.5900 percentage points, with paired 95% interval [-6.1711, -3.2304]. DALL-E 3 had the largest drop: from 0.968325 to 0.868475.

These results show sensitivity to input processing and support concern about dataset shortcuts. They do not prove that the detector was using format or size alone. Resizing and cropping can also remove useful forensic signals. JPEG Q90 performed better than PNG after resizing for SDXL and DALL-E 3, so the effects are not a simple uniform loss.

## Comparison with the paper

| Generator | Paper Table 1 AUC (reference) | Our native AUC | Native gap | 512 JPEG Q90 gap |
|---|---:|---:|---:|---:|
| SD1.4 | 0.996 | 0.999975 | +0.003975 | -0.005200 |
| SDXL | 0.974 | 0.997400 | +0.023400 | -0.016550 |
| DALL-E 3 | 0.902 | 0.983850 | +0.081850 | -0.033525 |

Paper values above are reference numbers from Table 1, not results of our run. Using the previously stated tolerance of 0.02 absolute AUC, native SD1.4 is inside the band; native SDXL and DALL-E 3 are outside it. For 512 JPEG Q90, SD1.4 and SDXL are inside the band; DALL-E 3 is outside it. For 512 PNG, only SD1.4 is inside.

Being inside this band does not establish reproduction. The paper averages each generator's AUC against five real-image sources and covers 13 generators. Our experiment uses one real source and three generators, with 200 images per source. The controlled versions also deliberately change the input images. Our higher native scores do not show an improvement over SPAI, and our three-generator mean should not be compared with the paper's full benchmark mean.

## Limitations

- The subset is small and uses only COCO real images. Source, scene and content differences may make the task easier or harder.
- Matching final format does not erase earlier JPEG compression. Matching dimensions does not match resampling history: many real images were upsampled, while larger fakes were downsampled. Center cropping also changes the visible content.
- The bootstrap treats images as the sampling units. It does not account for possible shared prompts across generators, training randomness or uncertainty on other datasets.
- I used a released checkpoint, not a newly trained model. Its hash is recorded, but the filename does not establish the exact training epoch or equivalence to every paper experiment. Dataset byte versions and the newer software environment may also contribute to differences.
- Original baseline inference was not repeated in the control session as a numerical regression check. The checkpoint, config and recorded environment identifiers matched, and all saved point metrics were recomputed from the raw scores.
- This project does not evaluate every generator, real source, training stage, ablation or competing method from the paper.

## Conclusion

The released SPAI model worked on Kaggle and achieved mean native AUC 0.993742 on our fixed subset. This fell to 0.907058 for 512 PNG and 0.938908 for 512 JPEG Q90. The main finding is that the very high native result is sensitive to image representation. A stronger follow-up would use real and fake data with better matched original resolution and compression histories, across more real sources. The current results are a partial evaluation, not a full reproduction of the paper.

## Saved work and references

- [Baseline scores, metrics and checks](results/evaluation/REPORT.md)
- [Control scores, paired comparisons and checks](results/controls/REPORT.md)
- [Kaggle baseline notebook](notebooks/spai_evaluation.ipynb) and [control notebook](notebooks/spai_controls.ipynb)
- [Evaluation code](evaluation/evaluate.py), [control code](evaluation/control_sizes.py), and [comparison code](evaluation/compare_controls.py)
- [Supplied paper PDF](docs/spai-fake-detection.pdf), Table 1 for paper reference values
- [SPAI project page](https://mever-team.github.io/spai/) and [official source](https://github.com/mever-team/spai)
- [Synthbuster v1](https://zenodo.org/records/10066460) and [COCO terms](https://cocodataset.org/dataset/termsofuse.htm)

To repeat the saved-score verification and paired comparison without GPU inference, run `python evaluation/compare_controls.py`. The detailed CSV/JSON files contain unrounded metrics and confidence intervals. No paper prediction scores were substituted for ours.
