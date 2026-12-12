# Size and format control

We ran the released SPAI checkpoint on the same 800 images as the first evaluation: 200 COCO real images and 200 fakes each from SD1.4, SDXL and DALL-E 3. Seed 42, Tesla T4, the same checkpoint, config and official scoring/preprocessing code. All 1,600 new scores completed on Kaggle. Preparation, inference and reporting together took 657.2 seconds according to the executed cell.

Each image was converted to RGB, resized with Pillow bicubic interpolation while keeping its aspect ratio, and center cropped to 512 by 512. We saved this crop as PNG and separately as JPEG quality 90 with 4:2:0 subsampling. We checked all final dimensions and formats; every JPEG had the same quantization tables. Original images and baseline scores were kept separately. This is an extra robustness experiment, not the paper's unchanged test protocol.

| Generator | Original native AUC | Original size, JPEG Q90 | 512 PNG | 512 JPEG Q90 |
|---|---:|---:|---:|---:|
| SD1.4 | 0.999975 | 0.998800 | 0.994525 | 0.990800 |
| SDXL | 0.997400 | 0.987300 | 0.937000 | 0.957450 |
| DALL-E 3 | 0.983850 | 0.968325 | 0.789650 | 0.868475 |
| Mean across generators | 0.993742 | 0.984808 | 0.907058 | 0.938908 |

Mean AUC fell by 8.6683 percentage points for PNG and 5.4833 points for JPEG Q90 compared with the original native run. Paired bootstrap 95% intervals for these changes are [-10.6818, -6.9468] and [-7.1701, -3.9978] points respectively.

The comparison with the previous JPEG Q90 run is more useful for checking size effects because the final JPEG settings are the same. After resizing and cropping, mean AUC fell from 0.984808 to 0.938908: a change of -4.5900 percentage points, with paired 95% interval [-6.1711, -3.2304]. DALL-E 3 was the most affected generator. Exact generator-level differences and intervals are in `paired_comparison.csv`.

Mean accuracy at threshold 0.5 was 0.946667 for original native inputs, 0.935833 for the original-size JPEG Q90 inputs, 0.821667 for 512 PNG, and 0.868333 for 512 JPEG Q90. Accuracy equals balanced accuracy in each generator comparison because it contains 200 real and 200 fake images. The reported mean averages those three comparisons; it is not ordinary accuracy on all 800 images.

AUC measures how often a randomly chosen fake receives a higher fake score than a randomly chosen real, counting ties as one half. AUC 0.5 is chance ranking; 1 is perfect ranking. It does not depend on the 0.5 classification threshold. For example, mean AUC 0.938908 does not mean 93.8908% of all images were classified correctly.

The reduction shows that the original high AUC depends partly on the input representation. It is consistent with a contribution from dataset shortcuts, but does not prove the detector was using file format or size alone. Resizing and cropping can remove real forensic signals too. Many real images were upsampled, while larger fakes were downsampled; matching final dimensions does not match their resampling histories. Saving an existing JPEG as PNG also cannot erase its old JPEG traces. Dataset source and content differences remain. JPEG Q90 actually performs better than PNG after resizing for SDXL and DALL-E 3, so the effects are not simply additive.

Paper Table 1 reference AUCs are 0.996 for SD1.4, 0.974 for SDXL and 0.902 for DALL-E 3. The 512 JPEG Q90 gaps are -0.005200, -0.016550 and -0.033525. The 512 PNG gaps are -0.001475, -0.037000 and -0.112350. With the previously stated absolute tolerance of 0.02, JPEG Q90 is inside the tolerance for SD1.4 and SDXL, while PNG is inside for SD1.4 only. These are descriptive comparisons, not reproduction claims: the paper averages five real sources, ours uses only pooled COCO real images, the subset is smaller, and these controls deliberately change the images.

`metrics.csv` and `metrics.json` contain the new AUC, accuracy and balanced accuracy with their image bootstrap intervals. `all_metrics.csv` includes the baseline. `auc_comparison.csv` contains the table above. `paired_comparison.csv` and JSON contain paired changes for all three metrics against both baselines. The paired bootstrap uses 2,000 replicates with seed 42, resamples real and fake images separately, shares the real sample across generators, and uses the same image indices across variants. The intervals describe sampling uncertainty on these sources, not uncertainty from training, prompt clusters or all possible datasets.

We independently recomputed every point metric from the downloaded raw scores and checked 3,200 total scores, the original manifest, labels, input hashes recorded for the controls, checkpoint hash, config and environment identifiers. The transformed image files were hash checked during Kaggle inference; we downloaded their manifest rather than the image files. We did not rerun original baseline images in the new session for a numerical regression test. The unchanged checkpoint and config support the comparison, but cannot exclude every session-level difference.

Run `python evaluation/compare_controls.py` locally to repeat the result checks and paired comparison. This does not run inference. The exported Kaggle scripts are included here for provenance. The original baseline is in `../evaluation/`.
