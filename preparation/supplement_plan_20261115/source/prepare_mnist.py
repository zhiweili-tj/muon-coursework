"""Prepare the official MNIST gzip files only after an explicit --download.

Resource identities are those in torchvision v0.18.0 datasets/mnist.py.
The checksum distinguishes MNIST from Fashion-MNIST's identically named files.
This script does not train or inspect predictive performance.
"""
import argparse
import gzip
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'mnist'
BASE_URL = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
RESOURCES = {
    'train-images-idx3-ubyte.gz': ('f68b3c2dcbeaaa9fbdd348bbdeb94873', (60000, 28, 28)),
    'train-labels-idx1-ubyte.gz': ('d53e105ee54ea40749a09fcbcd1e9432', (60000,)),
    't10k-images-idx3-ubyte.gz': ('9fb629c4189551a2d022fa330f9573f3', (10000, 28, 28)),
    't10k-labels-idx1-ubyte.gz': ('ec29112dd5afa0611ce80d1b7f02629c', (10000,)),
}


def validate_file(path):
    path = Path(path)
    expected, shape = RESOURCES[path.name]
    digest = hashlib.md5()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'{path.name}: official MNIST checksum mismatch; do not use Fashion-MNIST files')
    with gzip.open(path, 'rb') as handle:
        header = handle.read(4 * (1 + len(shape)))
        values = struct.unpack('>' + 'I' * (1 + len(shape)), header)
        if values != (0x0800 + len(shape), *shape):
            raise ValueError(f'{path.name}: invalid IDX header')
    return {'file': path.name, 'shape': list(shape), 'official_identity_verified': True}


def prepare(directory, split, download=False, verify=False):
    directory = Path(directory)
    names = [n for n in RESOURCES if split == 'all' or n.startswith('train' if split == 'train' else 't10k')]
    if not download and not verify:
        return {'mode': 'dry-run', 'network_requests': 0,
                'files': [{'path': str(directory / n), 'url': BASE_URL+n} for n in names]}
    output = []
    for name in names:
        target = directory / name
        if target.exists():
            output.append(validate_file(target))
            continue
        if not download:
            raise FileNotFoundError(f'Missing {target}; use --download only when execution is authorized')
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / (name+'.partial')
        # The downloaded data are checked before becoming an input to the runner.
        with urllib.request.urlopen(BASE_URL+name, timeout=60) as response, temporary.open('wb') as handle:
            while block := response.read(1024*1024):
                handle.write(block)
        expected = RESOURCES[name][0]
        with temporary.open('rb') as handle:
            actual = hashlib.file_digest(handle, 'md5').hexdigest()
        if actual != expected:
            raise ValueError(f'Download failed identity check: {temporary}; no final file installed')
        temporary.replace(target)
        output.append(validate_file(target))
    return {'mode': 'download' if download else 'verify', 'files': output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--split', choices=['train', 'test', 'all'], default='train')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--download', action='store_true')
    group.add_argument('--verify', action='store_true')
    group.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_dir, args.split, args.download, args.verify), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
