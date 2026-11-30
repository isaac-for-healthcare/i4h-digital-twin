# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download pinned reference sources and prepare local GLBs on demand."""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ._cache import cache_directory

logger = logging.getLogger(__name__)
_RANGE_CHUNK_BYTES = 8 * 1024 * 1024


class _RangeNotHonored(Exception):
    """The server answered a byte-range request without that byte range."""


def _download_ranges(url: str, destination: Path, size: int) -> None:
    """Fetch a known-size archive in parallel byte ranges without buffering it in memory."""
    with destination.open('wb') as stream:
        stream.truncate(size)

    def fetch(start: int) -> None:
        end = min(start + _RANGE_CHUNK_BYTES, size) - 1
        request = urllib.request.Request(url, headers={
            'User-Agent': 'i4h-digital-twin', 'Range': f'bytes={start}-{end}',
            'Accept-Encoding': 'identity',
        })
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                raise _RangeNotHonored(url)
            # Separate descriptors give concurrent writes independent file offsets.
            with destination.open('r+b') as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = response.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise http.client.IncompleteRead(b'', remaining)
                    stream.write(chunk)
                    remaining -= len(chunk)

    workers = ThreadPoolExecutor(max_workers=4)
    try:
        list(workers.map(fetch, range(0, size, _RANGE_CHUNK_BYTES)))
    finally:
        workers.shutdown(wait=True, cancel_futures=True)


def _download_stream(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={'User-Agent': 'i4h-digital-twin'})
    with urllib.request.urlopen(request, timeout=30) as response, destination.open('wb') as stream:
        shutil.copyfileobj(response, stream, 1024 * 1024)


def _checksum(path: Path, algorithm: str = 'sha256') -> str:
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _download(source: dict, cache: Path, suffix: str) -> Path:
    algorithm, expected = source['checksum'].split(':', 1)
    if algorithm not in {'sha256', 'md5'} or not re.fullmatch(r'[0-9a-f]+', expected):
        raise ValueError('Reference download requires a supported pinned checksum')
    size = source.get('size_bytes')
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise ValueError('Reference download size_bytes must be a positive integer')
    destination = cache / 'downloads' / (algorithm + '-' + expected + suffix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if _checksum(destination, algorithm) == expected:
            return destination
        logger.warning('Cached reference %s fails its checksum; downloading it again', destination)
        destination.unlink()
    urls = [source['url'], *source.get('alternate_urls', [])]
    for attempt in range(3):
        url = urls[attempt % len(urls)]
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            if size is None:
                _download_stream(url, temporary)
            else:
                try:
                    _download_ranges(url, temporary, size)
                except _RangeNotHonored:
                    logger.warning('%s does not serve byte ranges; downloading it as one stream', url)
                    _download_stream(url, temporary)
            if _checksum(temporary, algorithm) != expected:
                raise ValueError(f'Downloaded reference checksum mismatch: {url}')
            os.replace(temporary, destination)
            return destination
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise RuntimeError(
                    f'Reference download failed after 3 attempts: {source["url"]}. '
                    'Retry later; the source service or network is unavailable.'
                ) from error
            logger.warning('Reference download attempt %d/3 failed (%s); retrying', attempt + 1, error)
            time.sleep(2 ** attempt)
        finally:
            temporary.unlink(missing_ok=True)
    raise AssertionError('Unreachable download state')


def materialize(entry: dict, cache: Path | None = None) -> Path:
    """Download or build a checksum-verified local GLB for a catalog entry."""
    cache = Path(cache or os.environ.get('I4H_REFERENCE_CACHE') or cache_directory('references')).expanduser().resolve()
    kind = entry.get('kind', 'download-glb')
    if kind == 'download-glb':
        return _download(entry, cache, '.glb')
    if kind != 'voxel-man-labels':
        raise ValueError(f'Unsupported reference kind: {kind}')
    identity = dict(url=entry['url'], checksum=entry['checksum'], label_directory=entry['label_directory'],
                    first_slice=entry['first_slice'], slice_count=entry['slice_count'],
                    extraction=entry['extraction'], labels=entry['labels'],
                    anatomy=entry['anatomy'], converter_version=1)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = cache / 'prepared' / key
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'complete.json'
    if not manifest.is_file():
        archive = _download(entry, cache, '.zip')
        with tempfile.TemporaryDirectory(dir=folder, prefix='attempt-') as temporary:
            work = Path(temporary)
            model = work / 'reference.glb'
            _convert_labels(archive, entry, model)
            digest = _checksum(model)
            record = dict(file=digest + '.glb', sha256=digest)
            os.replace(model, folder / record['file'])
            marker = work / 'complete.json'
            marker.write_text(json.dumps(record, indent=2) + '\n')
            os.replace(marker, manifest)
    record = json.loads(manifest.read_text())
    model = folder / record['file']
    if _checksum(model) != record['sha256']:
        raise ValueError(f'Prepared reference checksum mismatch: {model}')
    return model


def _convert_labels(archive: Path, entry: dict, output: Path) -> None:
    """Extract a 1 mm VOXEL-MAN label surface into a glTF Y-up GLB."""
    import trimesh
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    extraction = entry['extraction']
    ids = entry['labels']
    with zipfile.ZipFile(archive) as source:
        members = [name for name in source.namelist()
                   if name.startswith(entry['label_directory'] + '/')
                   and re.fullmatch(r'labels\d+\.tif', Path(name).name)]
        members.sort(key=lambda name: int(Path(name).stem.removeprefix('labels')))
        if len(members) != entry['slice_count']:
            raise ValueError('Reference archive has unexpected label slices')
        numbers = [int(Path(name).stem.removeprefix('labels')) for name in members]
        if numbers != list(range(entry['first_slice'], entry['first_slice'] + entry['slice_count'])):
            raise ValueError('Reference archive has missing or duplicate label slices')
        slices = []
        for member in members:
            with source.open(member) as stream, Image.open(stream) as image:
                slices.append(np.isin(np.asarray(image), ids))
    mask = np.stack(slices)
    coordinates = np.nonzero(mask)
    if not len(coordinates[0]):
        raise ValueError('Selected reference labels are absent')
    lower = np.maximum([axis.min() - 3 for axis in coordinates], 0)
    upper = np.minimum([axis.max() + 4 for axis in coordinates], mask.shape)
    region = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
    field = gaussian_filter(mask[region].astype(np.float32), sigma=extraction['gaussian_sigma_voxels'])
    vertices, faces, _, _ = marching_cubes(field, extraction['marching_cubes_level'])
    vertices += lower
    vertices = vertices[:, [2, 1, 0]]
    vertices[:, 2] *= -1
    vertices *= np.asarray(extraction['voxel_spacing_mm']) * .001
    vertices = vertices[:, [0, 2, 1]] * [1, 1, -1]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces[:, [0, 2, 1]], process=False)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name=entry['anatomy'], geom_name=entry['anatomy'])
    output.write_bytes(scene.export(file_type='glb'))
