"""Dataset statistics and leakage check for the paper.
Usage: python pd_data_report.py [--csv data/dataset.csv] [--external data/external.csv]
                                [--runs pd_multiseed_outputs] [--thr 0.95]
"""
import argparse, glob, hashlib, os, re
from collections import Counter

import cv2
import numpy as np
import pandas as pd

OUT = 'data_report'
LOG = []


def say(text=''):
    print(text)
    LOG.append(str(text))


def descriptor(gray):
    """Ink map, 64x64, blurred: background-independent."""
    g = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(np.abs(g - np.median(g)), (5, 5), 0)


def unit(mat):
    mat = mat - mat.mean(1, keepdims=True)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)


def scan(df):
    rows, desc = [], []
    for path, label in zip(df['image_path'], df['label']):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'cannot read image: {path}')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        name = os.path.basename(path)
        low = path.lower()
        task = next((t for k, t in (('spiral', 'spiral'), ('wave', 'wave'), ('mea', 'meander'),
                                    ('circ', 'circle'), ('sp', 'spiral')) if k in low), 'unknown')
        pid = re.search(r'-([HP]\d+)\.', name)  # NewHandPD style, e.g. sp1-H1.jpg
        with open(path, 'rb') as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        rows.append({'image_path': path, 'label': int(label), 'task': task,
                     'participant': pid.group(1) if pid else None,
                     'width': img.shape[1], 'height': img.shape[0],
                     'format': os.path.splitext(name)[1].lower(),
                     'is_color': bool(np.ptp(img.astype(np.int16), axis=2).mean() > 3),
                     'light_background': bool(np.median(gray) > 127), 'md5': md5})
        desc.append(descriptor(gray))
    return pd.DataFrame(rows), np.stack(desc)


def group_sources(desc, thr):
    """Groups images that match after any of the 8 rotations/flips."""
    n = len(desc)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    base = unit(desc.reshape(n, -1))
    for flip in (False, True):
        for k in range(4):
            v = desc[:, :, ::-1] if flip else desc
            v = unit(np.rot90(v, k, axes=(1, 2)).reshape(n, -1))
            for s in range(0, n, 500):
                for i, j in zip(*np.where(v[s:s + 500] @ base.T >= thr)):
                    a, b = find(int(i) + s), find(int(j))
                    if a != b:
                        parent[a] = b
    ids = {}
    return np.array([ids.setdefault(find(i), len(ids)) for i in range(n)])


def describe(title, info):
    say(f'\n## {title}')
    say(f'Total images: {len(info)}')
    say(f'Healthy: {(info.label == 0).sum()} | Patient: {(info.label == 1).sum()} '
        f'| Patient %: {100 * info.label.mean():.2f}')
    say('\nImages per task and class (task is guessed from the path):')
    say(pd.crosstab(info.task, info.label).to_string())
    say(f'\nWidth: {info.width.min()}-{info.width.max()} (median {info.width.median():.0f})')
    say(f'Height: {info.height.min()}-{info.height.max()} (median {info.height.median():.0f})')
    say(f'Formats: {dict(Counter(info.format))}')
    say(f'Colour images: {info.is_color.sum()} | light background: {info.light_background.sum()}')
    say(f'Exact duplicate files: {info.md5.duplicated().sum()}')
    if info.participant.notna().any():
        known = info.dropna(subset=['participant'])
        people = known.drop_duplicates('participant')
        say(f'Participants from file names: Healthy {(people.label == 0).sum()}, '
            f'Patient {(people.label == 1).sum()}; files without ID: {info.participant.isna().sum()}')
        say(f'Images per participant: {dict(Counter(known.participant.value_counts()))}')
    else:
        say('Participants: no ID found in file names')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.environ.get('PD_CSV', 'data/dataset.csv'))
    ap.add_argument('--external', default=os.environ.get('PD_EXTERNAL_CSV', 'data/external.csv'))
    ap.add_argument('--runs', default='pd_multiseed_outputs')
    ap.add_argument('--thr', type=float, default=0.95)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    info, desc = scan(pd.read_csv(args.csv))
    ext, _ = scan(pd.read_csv(args.external))
    describe('Primary dataset', info)

    info['source_id'] = group_sources(desc, args.thr)
    sizes = info.source_id.value_counts()
    say(f'\nEstimated distinct source drawings (threshold {args.thr}): {len(sizes)}')
    say(f'Copies per source -> number of sources: {dict(sorted(Counter(sizes).items()))}')
    say(f'Groups with mixed labels (should be 0): '
        f'{(info.groupby("source_id").label.nunique() > 1).sum()}')

    describe('External dataset', ext)
    say(f'\nFiles shared by both datasets: {len(set(info.md5) & set(ext.md5))}')

    say('\n## Splits actually used (read from the training outputs)')
    source = dict(zip(info.image_path, info.source_id))
    folders = sorted(glob.glob(os.path.join(args.runs, 'seed_*')))
    if not folders:
        say(f'No split files found in {args.runs}')
    for folder in folders:
        parts = {n: pd.read_csv(os.path.join(folder, f'split_{n}.csv')) for n in ('train', 'val', 'test')}
        say(f'\n{os.path.basename(folder)}')
        for n, d in parts.items():
            say(f'  {n:5s}: total {len(d)}, healthy {(d.label == 0).sum()}, patient {(d.label == 1).sum()}')
        train_src = {source[p] for p in parts['train'].image_path}
        for n in ('val', 'test'):
            leak = np.mean([source[p] in train_src for p in parts[n].image_path])
            say(f'  {n} images whose source drawing is also in train: {100 * leak:.1f}%')

    info.to_csv(os.path.join(OUT, 'primary_images.csv'), index=False)
    ext.to_csv(os.path.join(OUT, 'external_images.csv'), index=False)
    # ready for a group-wise split: pd_multiseed_train.py splits on the 'subject' column
    info[['image_path', 'label']].assign(subject=info.source_id).to_csv(
        os.path.join(OUT, 'dataset_grouped.csv'), index=False)
    with open(os.path.join(OUT, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG))


if __name__ == '__main__':
    main()
