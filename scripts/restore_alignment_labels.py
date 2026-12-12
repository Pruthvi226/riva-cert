"""Prepare narrowly scoped development labels from pinned, verified public assets."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


CAMELYON_METADATA_SHA = 'a6e3528cf47b59396817749cf40c664730814bbf107fa42ed37951280484ab58'
CIFAR_SHA = '873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310'


def camelyon(archive_prefix, manifest_path, output):
    import pandas as pd

    from prepare_camelyon17_development import archive_metadata, subset

    prefix, metadata = archive_metadata(archive_prefix)
    if hashlib.sha256(metadata).hexdigest() != CAMELYON_METADATA_SHA:
        raise ValueError('Unexpected metadata in publisher-pinned archive prefix')
    candidates = subset(metadata, 42, 128)
    keys = []
    for row in candidates.itertuples(index=False):
        stem = f'patient_{row.patient}_node_{row.node}'
        path = prefix/'patches'/stem/f'patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png'
        keys.append(hashlib.sha256(str(path).encode()).hexdigest())
    candidates = candidates.assign(sample_id=keys)
    manifest = pd.read_parquet(manifest_path)
    selected = candidates.loc[candidates.sample_id.isin(manifest.sample_id)]
    if set(selected.sample_id) != set(manifest.sample_id):
        raise ValueError(f'Metadata only joins {len(selected)} of {len(manifest)} development rows')
    joined = selected.set_index('sample_id').loc[manifest.sample_id]
    for a, b in [('center', 'hospital'), ('role', 'role'), ('patient', 'patient_id'), ('slide', 'slide_id')]:
        if list(map(str, joined[a])) != list(map(str, manifest[b])):
            raise ValueError(f'Manifest and official metadata disagree on {a}')
    allowed = set(selected.index+1)
    labels = pd.read_csv(BytesIO(metadata), usecols=['tumor'], skiprows=lambda i: i!=0 and i not in allowed)
    if len(labels) != len(manifest) or not set(labels.tumor).issubset({0, 1}):
        raise ValueError('Unexpected label value or official training cohort scope')
    pd.DataFrame({'sample_id': selected.sample_id.to_numpy(), 'label': labels.tumor}).to_csv(output, index=False)
    print(f'Verified {len(labels)} official training-hospital labels on the recovered manifest.')


def cifar(path, cache, output):
    import torch

    if hashlib.sha256(path.read_bytes()).hexdigest() != CIFAR_SHA:
        raise ValueError('Pinned CIFAR-10N observation asset checksum failed')
    safe = [(np._core.multiarray._reconstruct, 'numpy.core.multiarray._reconstruct'), np.ndarray,
            np.dtype, np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(safe):
        labels = torch.load(path, weights_only=True, map_location='cpu')
    with np.load(cache, allow_pickle=False) as features:
        ids = np.asarray(features['ids'], dtype=int)
    vectors = [np.asarray(labels[key]) for key in ('clean_label', 'random_label1', 'random_label2')]
    if any(v.shape != (50000,) or not np.isin(v, np.arange(10)).all() for v in vectors):
        raise ValueError('Unexpected CIFAR-10 training annotation schema')
    classes = [2, 3, 4, 5, 6, 7]
    truth, first, repeat = [np.isin(values[ids], classes).astype(np.int8) for values in vectors]
    np.savez(output, ids=ids, truth=truth, first=first, repeat=repeat)
    print(f'Joined {len(ids)} cached CIFAR training features to the pinned observation source.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['camelyon17', 'cifar10n'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    (camelyon if args.dataset == 'camelyon17' else cifar)(args.source, args.manifest, args.output)
