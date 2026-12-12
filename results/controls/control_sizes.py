"""Run after restoring Version 2 and installing the baseline dependencies."""
import os
import hashlib
import json
from pathlib import Path
import runpy
import pandas as pd
from PIL import Image, ImageOps

BASE = Path(os.environ.get('SPAI_BASE', '/kaggle/input/notebooks/raoumairahmed/spai-reproduction-seed-42'))
OUT = Path('/kaggle/working/spai_controls')
OUT.mkdir(exist_ok=True)
DATA = OUT / 'data'
SIZE = int(os.environ.get('SPAI_CONTROL_SIZE', '512'))
assert SIZE >= 256
VARIANTS = ['matched%d_png' % SIZE, 'matched%d_jpeg_q90' % SIZE]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    manifest = pd.read_csv(BASE / 'spai_evaluation/manifest.csv')
    assert len(manifest) == 800 and not manifest.path.duplicated().any()
    rows = []
    for row in manifest.itertuples(index=False):
        source = BASE / 'spai_evaluation/data' / row.path
        assert digest(source) == row.sha256, source
        with Image.open(source) as image:
            # Preserve aspect ratio, then take the same center crop for both classes.
            image = ImageOps.fit(image.convert('RGB'), (SIZE, SIZE),
                                 method=Image.Resampling.BICUBIC, centering=(.5, .5))
            for variant in VARIANTS:
                target = DATA / variant / (row.path + ('.png' if variant.endswith('png') else '.jpg'))
                target.parent.mkdir(parents=True, exist_ok=True)
                if variant.endswith('png'):
                    image.save(target, format='PNG')
                else:
                    image.save(target, format='JPEG', quality=90, subsampling=2)
                with Image.open(target) as saved:
                    assert saved.size == (SIZE, SIZE)
                    rows.append(dict(variant=variant, path=row.path, label=row.label,
                        generator=row.generator, source=row.source, format=saved.format,
                        width=saved.width, height=saved.height, sha256=digest(target),
                        original_sha256=row.sha256, stored_path=str(target.relative_to(DATA)),
                        jpeg_tables=json.dumps(getattr(saved, 'quantization', None), sort_keys=True)))
    frame = pd.DataFrame(rows)
    for variant, group in frame.groupby('variant'):
        assert group['format'].nunique() == 1
        assert group.width.nunique() == group.height.nunique() == 1
        if variant.endswith('jpeg_q90'):
            assert group.jpeg_tables.nunique() == 1
    frame.to_csv(OUT / 'transformed_manifest.csv', index=False)
    manifest.to_csv(OUT / 'manifest.csv', index=False)
    frame.groupby(['variant', 'generator', 'label', 'format', 'width', 'height']).size().rename('n').to_csv(OUT / 'shortcut_audit.csv')
    print('Prepared and checked', len(frame), 'transformed images', flush=True)
    return manifest, frame


def main():
    manifest, transformed = prepare()
    # Reuse the baseline evaluator and reporting without running its downloader.
    baseline = runpy.run_path('/kaggle/working/evaluate.py', run_name='baseline_helpers')
    baseline.update(OUT=OUT, DATA=DATA)
    # Functions retain their original globals, so update those too.
    env = baseline['infer'].__globals__
    env.update(OUT=OUT, DATA=DATA)
    source = Path('/kaggle/working/evaluate.py').read_text()
    start = source.index('def infer(manifest):')
    end = source.index('\ndef metrics(', start)
    infer_source = source[start:end]
    infer_source = infer_source.replace("for variant in ['native', 'jpeg_q90']:", 'for variant in VARIANTS:')
    old_start = infer_source.index('            assert digest(DATA / row.path)')
    old_end = infer_source.index("                image = transform(", old_start)
    infer_source = infer_source[:old_start] + '''            record = transformed_index.loc[(variant, row.path)]
            path = DATA / record.stored_path
            assert digest(path) == record.sha256
            with Image.open(path) as im:
                im = im.convert('RGB')
''' + infer_source[old_end:]
    infer_source = infer_source.replace("digest(weights) + cfg.dump()", "digest(weights) + cfg.dump() + digest(OUT / 'transformed_manifest.csv')")
    env.update(VARIANTS=VARIANTS, transformed_index=transformed.set_index(['variant', 'path']))
    exec(compile(infer_source, 'baseline_infer_with_fixed_inputs', 'exec'), env)
    (OUT / 'protocol.json').write_text(json.dumps(dict(seed=42, size=SIZE,
        variants=VARIANTS, resize='Pillow ImageOps.fit bicubic, aspect-preserving resize and center crop',
        baseline_manifest_sha256=digest(BASE / 'spai_evaluation/manifest.csv'),
        limitation='Final size and encoding matched; earlier compression and resampling histories remain.'), indent=2))
    env['infer'](manifest)
    env['report']()
    print('CONTROL INFERENCE COMPLETE', flush=True)


if __name__ == '__main__':
    main()
