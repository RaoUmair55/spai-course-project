"""Fixed SPAI subset. Run inside the Kaggle notebook after setup."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time
import urllib.request

import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

SEED = 42
N = int(os.environ.get('SPAI_SUBSET_SIZE', '200'))
BOOTSTRAPS = int(os.environ.get('SPAI_BOOTSTRAPS', '2000'))
REPO = Path('/kaggle/working/spai')
OUT = Path('/kaggle/working/spai_evaluation')
DATA = OUT / 'data'
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
GENERATORS = {'sd14': 'SD1.4', 'sdxl': 'SDXL', 'dalle3': 'DALLE3'}
# Reference values only: paper Table 1 averages over five real sources.
PAPER_AUC = {'SD1.4': .996, 'SDXL': .974, 'DALLE3': .902}
TOLERANCE = .02

def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def selected_rows():
    rows = []
    for key in ['real_coco'] + ['fake_' + k for k in GENERATORS]:
        frame = pd.read_csv(REPO / 'data' / (key + '.csv'))
        frame = frame[frame.split == 'test'].sort_values('image').reset_index(drop=True)
        assert 0 < N <= len(frame)
        chosen = np.random.default_rng(SEED).choice(len(frame), N, replace=False)
        for image in sorted(frame.iloc[chosen].image):
            label = int(key.startswith('fake_'))
            rows.append(dict(path=image, label=label,
                             generator=GENERATORS[key[5:]] if label else 'real',
                             source='Synthbuster-v1' if label else 'COCO-test2017'))
    return rows

def prepare():
    from remotezip import RemoteZip
    rows = selected_rows()
    selection = pd.DataFrame(rows)
    selection.to_csv(OUT / 'selection.csv', index=False)
    pending = [r for r in rows if r['label'] and not (DATA / r['path']).exists()]
    if pending:
        url = 'https://zenodo.org/records/10066460/files/synthbuster.zip?download=1'
        with RemoteZip(url, timeout=60) as archive:
            members = archive.namelist()
            for i, row in enumerate(pending):
                suffix = '/'.join(Path(row['path']).parts[-2:])
                matches = [m for m in members if m.endswith('/' + suffix) or m == suffix]
                assert len(matches) == 1, (suffix, matches)
                dest = DATA / row['path']
                dest.parent.mkdir(parents=True, exist_ok=True)
                content = archive.read(matches[0])
                with Image.open(io.BytesIO(content)) as im:
                    im.verify()
                dest.write_bytes(content)
                if i % 25 == 0:
                    print('Downloaded fake', i + 1, '/', len(pending), flush=True)
    for row in rows:
        path = DATA / row['path']
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = 'https://s3.amazonaws.com/images.cocodataset.org/test2017/' + path.name
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                image.verify()
            path.write_bytes(response.content)
        with Image.open(path) as image:
            row.update(format=image.format, width=image.width, height=image.height,
                       bytes=path.stat().st_size, sha256=digest(path))
            tables = getattr(image, 'quantization', None)
            row['jpeg_tables'] = json.dumps(tables, sort_keys=True) if tables else ''
            # JPEG quality is not stored explicitly. Fit standard Pillow tables; report error.
            row['jpeg_quality_estimate'] = None
            row['jpeg_quality_fit_mae'] = None
            if tables:
                best = None
                for q in range(1, 101):
                    buf = io.BytesIO()
                    Image.new('RGB', (8, 8)).save(buf, format='JPEG', quality=q)
                    buf.seek(0)
                    with Image.open(buf) as reference:
                        rt = reference.quantization
                        errors = [abs(a-b) for k in tables if k in rt
                                  for a,b in zip(tables[k], rt[k])]
                    err = float(np.mean(errors))
                    if best is None or err < best[0]:
                        best = (err, q)
                row['jpeg_quality_fit_mae'], row['jpeg_quality_estimate'] = best
    manifest = pd.DataFrame(rows)
    assert not manifest.path.duplicated().any()
    assert not manifest.sha256.duplicated().any(), 'Duplicate image content in subset'
    manifest.to_csv(OUT / 'manifest.csv', index=False)
    return manifest

def audit(manifest):
    summary = []
    for group, frame in manifest.groupby('generator'):
        summary.append(dict(generator=group, n=len(frame),
                            formats=frame.format.value_counts().to_dict(),
                            width=frame.width.describe().to_dict(),
                            height=frame.height.describe().to_dict(),
                            jpeg_quality_estimate=frame.jpeg_quality_estimate.describe().to_dict()))
    real = manifest[manifest.label == 0]
    warnings = []
    for generator in GENERATORS.values():
        fake = manifest[manifest.generator == generator]
        formats = sorted(set(manifest.format))
        tv = .5 * sum(abs((real.format == f).mean() - (fake.format == f).mean()) for f in formats)
        area_ks = float(ks_2samp(real.width * real.height, fake.width * fake.height).statistic)
        warnings.append(dict(generator=generator, format_total_variation=float(tv),
                             pixel_area_ks=area_ks, large_difference=bool(tv > .2 or area_ks > .3)))
    (OUT / 'shortcut_audit.json').write_text(json.dumps(clean_json(dict(groups=summary, comparisons=warnings,
        note='Quality is estimated from quantization tables, not recovered encoder settings. '
             'Q90 control equalizes final encoding only; prior JPEG and size confounds remain.')), indent=2, allow_nan=False))
    print('Shortcut audit:', warnings, flush=True)
    return warnings

def infer(manifest):
    import sys
    import torch
    sys.path.insert(0, str(REPO))
    from spai.config import get_custom_config
    from spai.models import build_cls_model
    from spai.data.data_finetune import build_transform
    from spai.__main__ import validate
    from spai.models import losses
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg = get_custom_config(str(REPO / 'configs/spai.yaml'))
    cfg.defrost()
    cfg.SEED = SEED
    cfg.MODEL.FEATURE_EXTRACTION_BATCH = 8
    cfg.freeze()
    weights = REPO / 'weights/spai.pth'
    model = build_cls_model(cfg)
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.cuda().eval()
    criterion = losses.build_loss(cfg)
    transform = build_transform(False, cfg)
    fingerprint = hashlib.sha256((digest(OUT / 'manifest.csv') + digest(weights) + cfg.dump()).encode()).hexdigest()
    score_path = OUT / 'scores.csv'
    done = set()
    if score_path.exists():
        old = pd.read_csv(score_path)
        assert set(old.fingerprint) == {fingerprint}, 'Resume config or input mismatch'
        assert not old.duplicated(['variant', 'path']).any()
        done = set(zip(old.variant, old.path))
    header = not score_path.exists()
    start = time.perf_counter()
    count = 0
    for variant in ['native', 'jpeg_q90']:
        for index, row in manifest.iterrows():
            if (variant, row.path) in done:
                continue
            assert digest(DATA / row.path) == row.sha256
            with Image.open(DATA / row.path) as im:
                im = im.convert('RGB')
                if variant == 'jpeg_q90':
                    buffer = io.BytesIO()
                    im.save(buffer, format='JPEG', quality=90, subsampling=2)
                    buffer.seek(0)
                    im = Image.open(buffer).convert('RGB')
                image = transform(image=np.array(im))['image'].unsqueeze(0).unsqueeze(1)
            # Use the repo's evaluator, including sigmoid, rather than a second scoring rule.
            batch = ([image], torch.tensor([float(row.label)]), torch.tensor([index]))
            _, _, _, _, predictions = validate(cfg, [batch], model, criterion, None,
                                                verbose=False, return_predictions=True)
            score = predictions[index][0]
            assert np.isfinite(score) and 0 <= score <= 1
            result = dict(variant=variant, path=row.path, label=int(row.label),
                          generator=row.generator, source=row.source, score=score, fingerprint=fingerprint)
            with score_path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(result))
                if header:
                    writer.writeheader()
                    header = False
                writer.writerow(result)
                stream.flush()
                os.fsync(stream.fileno())
            count += 1
            if count % 25 == 0:
                elapsed = time.perf_counter() - start
                remaining = (2 * len(manifest) - len(done) - count) * elapsed / count
                print(variant, count, 'new scores; remaining estimate minutes:', round(remaining / 60, 1), flush=True)
                if remaining > 3600:
                    raise RuntimeError('Projected remaining run exceeds 1 hour. Review estimate before continuing.')
    (OUT / 'run.json').write_text(json.dumps(dict(seed=SEED, subset_size=N,
        bootstraps=BOOTSTRAPS, fingerprint=fingerprint, checkpoint_sha256=digest(weights),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
        source_commit='8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4'), indent=2))
    (OUT / 'config.yaml').write_text(cfg.dump())

def metrics(y, p):
    pred = p >= .5
    return np.array([roc_auc_score(y, p), accuracy_score(y, pred), balanced_accuracy_score(y, pred)])

def report():
    scores = pd.read_csv(OUT / 'scores.csv')
    manifest = pd.read_csv(OUT / 'manifest.csv')
    assert len(scores) == 2 * len(manifest)
    rng = np.random.default_rng(SEED)
    rows = []
    for variant, frame in scores.groupby('variant'):
        real = frame[frame.label == 0].score.to_numpy()
        fake = {g: frame[frame.generator == g].score.to_numpy() for g in GENERATORS.values()}
        values = {}
        samples = {g: [] for g in fake}
        mean_samples = []
        for g, fp in fake.items():
            values[g] = metrics(np.r_[np.zeros(len(real)), np.ones(len(fp))], np.r_[real, fp])
        # Reuse each resampled real pool across generators to preserve the shared-real dependence.
        for _ in range(BOOTSTRAPS):
            rp = rng.choice(real, len(real), replace=True)
            trial = []
            for g, fp in fake.items():
                bp = rng.choice(fp, len(fp), replace=True)
                result = metrics(np.r_[np.zeros(len(rp)), np.ones(len(bp))], np.r_[rp, bp])
                samples[g].append(result)
                trial.append(result)
            mean_samples.append(np.mean(trial, axis=0))
        values['macro_mean'] = np.mean(list(values.values()), axis=0)
        samples['macro_mean'] = mean_samples
        for g, result in values.items():
            low, high = np.quantile(samples[g], [.025, .975], axis=0)
            row = dict(variant=variant, generator=g, n_real=len(real),
                       n_fake=N if g != 'macro_mean' else len(fake)*N)
            for i, name in enumerate(['auc', 'accuracy', 'balanced_accuracy']):
                row.update({name: float(result[i]), name+'_ci_low': float(low[i]), name+'_ci_high': float(high[i])})
            row['paper_auc_five_real_sources'] = PAPER_AUC.get(g)
            row['gap_to_paper'] = float(result[0] - PAPER_AUC[g]) if g in PAPER_AUC else None
            row['tolerance_absolute_auc'] = TOLERANCE
            row['claim'] = 'subset evaluation; protocol differs, not a full reproduction'
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'metrics.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(rows, indent=2))
    print(frame.to_string(index=False), flush=True)

def self_check():
    assert np.allclose(metrics(np.array([0,0,1,1]), np.array([.1,.2,.8,.9])), [1,1,1])
    assert metrics(np.array([0,1]), np.array([.5,.5]))[0] == .5
    first = selected_rows()
    assert first == selected_rows() and len(first) == 4*N
    assert sum(r['label'] == 0 for r in first) == N

if __name__ == '__main__':
    self_check()
    manifest = prepare()
    audit(manifest)
    infer(manifest)
    report()
