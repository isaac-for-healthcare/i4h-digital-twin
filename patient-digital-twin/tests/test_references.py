# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in anatomy reference catalog, local GLB resolution, and label-archive materialization."""
import hashlib
import io
import zipfile

import numpy as np
import pytest
import trimesh
from patient_digital_twin import _reference_assets as assets
from patient_digital_twin import references
from patient_digital_twin.references import (
    load_catalog,
    load_references,
    resolve_references,
)
from PIL import Image


def test_catalog_entries_and_local_glb_resolution(tmp_path, monkeypatch):
    catalog = load_catalog()
    assert len(catalog) == 6
    for reference_id, entry in catalog.items():
        assert entry['license'] == 'CC-BY-4.0', reference_id
        assert entry['source_url'].startswith('https://') and entry['url'].startswith('https://'), reference_id
        algo, _, digest = entry['checksum'].partition(':')
        assert algo == 'sha256' and len(digest) == 64 and entry['description'] and entry['nodes'], reference_id
        if entry.get('kind') == 'voxel-man-labels':
            assert entry['labels'] and entry['extraction'], reference_id

    prepared = tmp_path / 'prepared.glb'
    prepared.write_bytes(b'prepared glb')
    monkeypatch.setattr(references, 'materialize', lambda entry, cache=None: prepared)

    aorta = load_references({'aorta': 'hra-blood-vasculature-female-v1.3'}, include_major_branches=True)['aorta']
    assert 'VH_F_aortic_arch' in aorta['nodes']
    assert aorta['branches'] and set(aorta['branches']) <= set(aorta['nodes'])
    assert resolve_references({'aorta': 'hra-blood-vasculature-female-v1.3'})['aorta']['branches'] == []

    local = tmp_path / 'liver.glb'
    local.write_bytes(b'fixture glb')
    item = load_references({'liver': local})['liver']
    assert item['model'] == local.resolve() and item['nodes'] is None and item['branches'] == []

    with pytest.raises(FileNotFoundError, match='Reference GLB not found'):
        resolve_references({'liver': tmp_path / 'missing.glb'})
    with pytest.raises(ValueError, match='no named major branches for aorta'):
        resolve_references({'aorta': local}, include_major_branches=True)
    with pytest.raises(ValueError, match='Unknown anatomy reference'):
        resolve_references({'colon': 'unknown-ref'})
    with pytest.raises(ValueError, match='no node selection for liver'):
        resolve_references({'liver': 'voxel-man-colon-male-15882019'})


def test_label_recipe_materialization_and_checksum_cache(tmp_path, monkeypatch):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        for index in range(6):
            labels = np.zeros((10, 12), np.uint16)
            if 1 <= index <= 4:
                labels[2:8, 3:9] = 511
            image = io.BytesIO()
            Image.fromarray(labels).save(image, format='TIFF')
            archive.writestr(f'source/labels/labels{100 + index}.tif', image.getvalue())
    data = stream.getvalue()
    monkeypatch.setattr(assets.urllib.request, 'urlopen', lambda *args, **kwargs: io.BytesIO(data))

    with pytest.raises(ValueError, match='pinned sha256 checksum'):
        assets._download(
            {'url': 'https://example.org/source.zip', 'checksum': 'md5:' + hashlib.md5(data).hexdigest()},
            tmp_path / 'md5-cache',
            '.zip',
        )
    bad_source = {'url': 'https://example.org/source.zip', 'checksum': 'sha256:' + '0' * 64}
    with pytest.raises(ValueError, match='Downloaded reference checksum'):
        assets._download(bad_source, tmp_path / 'bad-cache', '.zip')

    entry = {
        'anatomy': 'aorta',
        'kind': 'voxel-man-labels',
        'url': 'https://example.org/source.zip',
        'checksum': 'sha256:' + hashlib.sha256(data).hexdigest(),
        'label_directory': 'source/labels',
        'first_slice': 100,
        'slice_count': 6,
        'labels': [511],
        'extraction': {'gaussian_sigma_voxels': 0.6, 'marching_cubes_level': 0.5, 'voxel_spacing_mm': [1, 1, 1]},
    }
    model = assets.materialize(entry, tmp_path / 'cache')
    scene = trimesh.load(model, force='scene', process=False)
    assert 'aorta' in scene.graph.nodes_geometry and np.isfinite(scene.bounds).all()

    monkeypatch.setattr(assets.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('Redownloaded cached asset'))
    assert assets.materialize(entry, tmp_path / 'cache') == model
