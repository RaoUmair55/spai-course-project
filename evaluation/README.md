# SPAI subset evaluation

Run `notebooks/spai_evaluation.ipynb` on Kaggle with GPU and Internet enabled. The notebook embeds `evaluate.py` and reuses setup from the successful inference notebook.

## Data

The default selection is 200 shared real images and 200 fakes for each of SD1.4, SDXL and DALL-E 3: 800 unique images, 400 per binary comparison. `selection_seed42.csv` fixes the paths and labels before downloading. Set `SPAI_SUBSET_SIZE` to change the count. Selection uses seed 42 and sorted official test CSVs at commit `8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4`. No validation or training images are selected.

- Synthbuster v1: https://zenodo.org/records/10066460 . 9,000 images, 1,000 per generator, full archive 12.4 GB. CC BY-NC-SA 4.0. Only selected members are requested using HTTP ranges. The three selected generators are in SPAI Table 1. The same archive also covers Glide, SD1.3, SD2, DALL-E 2, Firefly and Midjourney v5; those are outside this first run.
- COCO test2017: selected from SPAI's 1,000-image real COCO manifest, downloaded individually from the official COCO image host. Image rights follow the original Flickr terms; the COCO annotation/website CC BY 4.0 licence does not cover all images: https://cocodataset.org/dataset/termsofuse.htm . Selected byte sizes are measured in the final manifest.

The paper's other real sources (ImageNet, Open Images, FODB and RAISE) and its extra generated sources are not included. This makes the evaluation a COCO-only subset comparison, not the full Table 1 protocol.

## Outputs and resume

`/kaggle/working/spai_evaluation/` contains the selection, manifest, shortcut audit, per-image scores, configuration, run metadata and metrics in CSV/JSON. The manifest has `path,label,generator,source,format,width,height` plus byte sizes, hashes and JPEG quantization information. Paths are relative to its `data/` subdirectory.

Scores are flushed to disk after each image. Reruns skip finished `(variant,path)` pairs after checking the manifest, checkpoint and model config fingerprint. Save the Kaggle output version before ending a session. For a new session, attach that output and copy `spai_evaluation/` back into `/kaggle/working/` first. Disk resume is not a guarantee against losing an unsaved Kaggle session.

The official `build_transform`, model, loss and `validate` evaluator are used. Small patch feature chunks save memory. The evaluator applies sigmoid. Native-resolution inference is retained. A single-image call can emit a harmless TorchMetrics single-class warning; aggregate metrics are computed later from the complete score CSV.

## Shortcut check

Audit format counts, JPEG quantization tables, estimated JPEG quality, width, height and pixel-area distribution. JPEG quality is a best fit to Pillow's standard tables, not an exact recovered encoder quality. PNG has no JPEG quality.

Expect JPEG real vs PNG fake and different resolutions. The extra `jpeg_q90` variant re-encodes every real and fake with Pillow JPEG quality 90, 4:2:0, without resizing. This controls final file format and encoder settings but does not undo earlier JPEG history or match sizes. Native results stay separate. A future size control should match real/fake resolution bins or use an explicitly labeled common-resize experiment; resizing changes SPAI's spectral evidence.

## Metrics and interpretation

For each generator, use all its fake scores versus the same real pool. Report ROC AUC, accuracy and balanced accuracy with `score >= 0.5` as fake. The mean is a macro mean over generators. Bootstrap 2,000 times, stratifying by real/fake class and reusing each sampled real pool across the three generator comparisons. Percentile intervals are the 2.5th and 97.5th percentiles. They reflect image sampling on this fixed checkpoint, not training uncertainty or full dataset shift. Fake images across generators may share prompt provenance; the mean interval does not model that extra dependence.

Paper reference AUCs are stored separately: SD1.4 0.996, SDXL 0.974, DALL-E 3 0.902 (Table 1). They average comparisons across five real sources; ours uses only COCO. A predeclared descriptive tolerance is 0.02 absolute AUC. Even a result inside that band is only subset agreement, not a full reproduction. Do not tune the threshold, subset or checkpoint on these test results.

Time estimate before the run: 10-30 minutes for downloads and two inference variants, depending on network. An early throughput estimate stops the run if remaining inference is projected above one hour.
