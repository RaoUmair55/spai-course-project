"""Verify saved Kaggle scores and compare the same images with paired bootstrap."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/controls'
BASE = ROOT / 'results/evaluation'
GENERATORS = ['SD1.4', 'SDXL', 'DALLE3']
NAMES = ['auc', 'accuracy', 'balanced_accuracy']


def point(real, fake):
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    p = np.r_[real, fake]
    return np.array([roc_auc_score(y, p), accuracy_score(y, p >= .5),
                     balanced_accuracy_score(y, p >= .5)])


def bootstrap(real, fake, rc, fc):
    comparisons = (fake[None, :] > real[:, None]).astype(float)
    comparisons += .5 * (fake[None, :] == real[:, None])
    auc = np.sum((rc @ comparisons) * fc, axis=1) / (len(real) * len(fake))
    acc = .5 * ((rc @ (real < .5)) / len(real) + (fc @ (fake >= .5)) / len(fake))
    return np.column_stack([auc, acc, acc])


def main():
    baseline = pd.read_csv(BASE / 'scores.csv')
    controls = pd.read_csv(OUT / 'scores.csv')
    original = pd.read_csv(BASE / 'manifest.csv')
    manifest = pd.read_csv(OUT / 'manifest.csv')
    pd.testing.assert_frame_equal(original, manifest)
    br = json.loads((BASE / 'run.json').read_text())
    cr = json.loads((OUT / 'run.json').read_text())
    for key in ['seed', 'subset_size', 'bootstraps', 'checkpoint_sha256', 'source_commit', 'torch', 'gpu']:
        assert br[key] == cr[key], key
    assert (BASE / 'config.yaml').read_bytes() == (OUT / 'config.yaml').read_bytes()
    transformed = pd.read_csv(OUT / 'transformed_manifest.csv')
    assert len(transformed) == 1600
    for variant, frame in transformed.groupby('variant'):
        assert len(frame) == 800 and not frame.path.duplicated().any()
        assert set(frame.width) == set(frame.height) == {512}
        assert frame['format'].nunique() == 1
        assert frame.set_index('path').original_sha256.to_dict() == manifest.set_index('path').sha256.to_dict()
        if variant.endswith('jpeg_q90'):
            assert frame.jpeg_tables.nunique() == 1
    fingerprint = hashlib.sha256((hashlib.sha256((OUT/'manifest.csv').read_bytes()).hexdigest()
        + cr['checkpoint_sha256'] + (OUT/'config.yaml').read_text()
        + hashlib.sha256((OUT/'transformed_manifest.csv').read_bytes()).hexdigest()).encode()).hexdigest()
    assert fingerprint == cr['fingerprint'] == controls.fingerprint.iloc[0]
    scores = pd.concat([baseline, controls], ignore_index=True)
    assert not scores.duplicated(['variant', 'path']).any()
    assert len(scores) == 3200 and scores.score.between(0, 1).all()
    variants = list(scores.variant.unique())
    values, samples, arrays = {}, {}, {}
    for variant, frame in scores.groupby('variant'):
        assert len(frame) == 800 and set(frame.path) == set(manifest.path)
        joined = frame.merge(manifest[['path', 'label', 'generator', 'source']], on='path', suffixes=('', '_expected'))
        for key in ['label', 'generator', 'source']:
            assert (joined[key] == joined[key+'_expected']).all()
        real = frame[frame.label == 0].sort_values('path').score.to_numpy()
        for g in GENERATORS:
            fake = frame[frame.generator == g].sort_values('path').score.to_numpy()
            assert len(real) == len(fake) == 200
            arrays[variant, g] = (real, fake)
            values[variant, g] = point(real, fake)
    saved_metrics = pd.concat([pd.read_csv(BASE/'metrics.csv'), pd.read_csv(OUT/'metrics.csv')])
    for row in saved_metrics.itertuples():
        expected = (np.mean([values[row.variant, g] for g in GENERATORS], axis=0)
                    if row.generator == 'macro_mean' else values[row.variant, row.generator])
        assert np.allclose(expected, [getattr(row, name) for name in NAMES], atol=1e-12)
    rng = np.random.default_rng(42)
    draws = {g: [] for g in ['real'] + GENERATORS}
    for _ in range(2000):
        for g in draws:
            draws[g].append(np.bincount(rng.integers(0, 200, 200), minlength=200))
    draws = {g: np.array(x, dtype=float) for g, x in draws.items()}
    for variant in variants:
        for g in GENERATORS:
            real, fake = arrays[variant, g]
            samples[variant, g] = bootstrap(real, fake, draws['real'], draws[g])
        values[variant, 'macro_mean'] = np.mean([values[variant, g] for g in GENERATORS], axis=0)
        samples[variant, 'macro_mean'] = np.mean([samples[variant, g] for g in GENERATORS], axis=0)
    rows = []
    for control in controls.variant.unique():
        for reference in baseline.variant.unique():
            for g in GENERATORS + ['macro_mean']:
                delta = values[control, g] - values[reference, g]
                lo, hi = np.quantile(samples[control, g] - samples[reference, g], [.025, .975], axis=0)
                row = dict(control=control, reference=reference, generator=g)
                for i, name in enumerate(NAMES):
                    row.update({name+'_delta': delta[i], name+'_delta_ci_low': lo[i], name+'_delta_ci_high': hi[i]})
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'paired_comparison.csv', index=False)
    (OUT/'paired_comparison.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
    saved_metrics.to_csv(OUT/'all_metrics.csv', index=False)
    summary = saved_metrics.pivot(index='generator', columns='variant', values='auc').reindex(GENERATORS+['macro_mean'])
    summary.to_csv(OUT/'auc_comparison.csv')
    verification = dict(seed=42, bootstrap_replicates=2000, scores_checked=3200,
        controls_scores=1600, same_original_manifest=True, same_config=True, same_checkpoint=True,
        all_point_metrics_recomputed=True, final_formats_and_sizes_matched=True,
        bootstrap='Paired stratified image bootstrap, same real pool across generators and same indices across variants; percentile 95% intervals.',
        limitation='No fresh baseline inference regression check; transformed image hashes were checked during Kaggle inference, images not downloaded locally.')
    (OUT/'verification.json').write_text(json.dumps(verification, indent=2))
    print(summary.to_string())
    print(result[result.generator=='macro_mean'][['control','reference','auc_delta','auc_delta_ci_low','auc_delta_ci_high']].to_string(index=False))
    # Keep JSON portable: the macro mean has no single paper reference value.
    for path in [OUT/'metrics.json']:
        value = json.loads(path.read_text())
        def clean(x):
            if isinstance(x, dict): return {k:clean(v) for k,v in x.items()}
            if isinstance(x, list): return [clean(v) for v in x]
            if isinstance(x, float) and not np.isfinite(x): return None
            return x
        path.write_text(json.dumps(clean(value), indent=2, allow_nan=False))


if __name__ == '__main__':
    assert np.allclose(point(np.array([.1,.2]), np.array([.8,.9])), [1,1,1])
    assert bootstrap(np.array([.5]),np.array([.5]),np.ones((1,1)),np.ones((1,1)))[0,0] == .5
    main()
