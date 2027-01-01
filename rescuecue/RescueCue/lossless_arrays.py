"""Lossless storage for sparse masks/IDs; float images stay ordinary NPY files.

This module is copied into the isolated legacy package and source-bound there.
It does not reduce precision, change a voxel, or accept unbound archives.
"""
import hashlib
import math
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

FORMAT = 'rescuecue-lossless-array-npz-v1'
DTYPES = {'|b1', '|u1', '<u4', '<u8'}


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def raw_sha(array):
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(contiguous).cast('B')).hexdigest()


def save(path, array):
    array = np.ascontiguousarray(array)
    if array.dtype.str not in DTYPES:
        raise ValueError('Lossless compressed storage is restricted to masks and unsigned IDs')
    path = Path(path).with_suffix('.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, array=array)
            stream.flush()
            os.fsync(stream.fileno())
        # Every stored artifact must pass byte-exact round trip before commit.
        with np.load(temporary, allow_pickle=False) as archive:
            restored = archive['array']
            if (restored.dtype != array.dtype or restored.shape != array.shape or
                    raw_sha(restored) != raw_sha(array)):
                raise RuntimeError('Lossless storage round trip changed array bytes')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return dict(path=str(path.resolve()), sha256=file_sha(path), bytes=path.stat().st_size,
                format=FORMAT, shape=list(array.shape), dtype=array.dtype.str,
                uncompressed_bytes=array.nbytes, array_bytes_sha256=raw_sha(array))


def load(entry, verify=True):
    if entry.get('format') != FORMAT:
        raise ValueError('Wrong lossless storage format')
    shape = entry.get('shape')
    dtype = entry.get('dtype')
    if (not isinstance(shape, list) or not 1 <= len(shape) <= 4 or
            not all(type(n) is int and n >= 0 for n in shape) or dtype not in DTYPES):
        raise ValueError('Invalid bound shape or dtype')
    nbytes = math.prod(shape) * np.dtype(dtype).itemsize
    if type(entry.get('uncompressed_bytes')) is not int or entry['uncompressed_bytes'] != nbytes:
        raise ValueError('Uncompressed storage byte count differs')
    path = Path(entry['path'])
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        raise ValueError('Lossless artifact is missing or resized')
    if verify and file_sha(path) != entry['sha256']:
        raise ValueError('Lossless artifact content hash changed')
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != 1 or entries[0].filename != 'array.npy' or
                not nbytes <= entries[0].file_size <= nbytes + 1024):
            raise ValueError('Archive payload differs from the bound array')
    with np.load(path, allow_pickle=False) as archive:
        array = np.ascontiguousarray(archive['array'])
    if (array.dtype.str != dtype or list(array.shape) != shape or array.nbytes != nbytes or
            raw_sha(array) != entry['array_bytes_sha256']):
        raise ValueError('Lossless array header or voxel bytes changed')
    array.flags.writeable = False
    return array
