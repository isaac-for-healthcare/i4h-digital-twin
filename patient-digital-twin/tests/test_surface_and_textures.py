# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Surface cleanup, UV seam preservation, texture caching, defaults, and worker IPC."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
import yaml
from patient_digital_twin import (
    HumanBody,
    MeshGeometry,
    SegmentationImporter,
    SurfaceMaterial,
    TextureOptions,
    TextureReference,
    TextureRuntime,
    prepare_surface,
    texturing,
)
from patient_digital_twin.anatomy import CATALOG
from patient_digital_twin.quality import repair
from patient_digital_twin.texturing import _trellis, default_texture_reference
from patient_digital_twin.texturing._trellis import match_tile_palette
from PIL import Image
from pxr import Usd, UsdGeom


def test_surface_cleanup_smooths_voxel_steps_and_preserves_components():
    z, y, x = np.indices((25, 65, 65))
    labels = (((x - 32) ** 2 + (y - 32) ** 2 + ((z - 12) * 3) ** 2) < 24 ** 2).astype(np.uint8)
    anatomy = SegmentationImporter(
        labels, {1: 'liver'}, affine_xyz_to_imaging_m=np.diag([0.001, 0.001, 0.003, 1.0])
    ).to_anatomy_collection()
    mesh = anatomy.structures['liver'].mesh
    before_verts = mesh.vertices.copy()

    result = prepare_surface(mesh)
    np.testing.assert_array_equal(mesh.vertices, before_verts)
    before, after = result.measurements['before'], result.measurements['after']
    assert after['p95_adjacent_normal_angle_deg'] < 0.55 * before['p95_adjacent_normal_angle_deg']
    assert abs(after['volume_mm3'] / before['volume_mm3'] - 1) < 0.02
    assert after['watertight'] and after['euler_characteristic'] == before['euler_characteristic'] == 2

    pieces = [trimesh.creation.box(extents=[size] * 3) for size in (0.04, 0.01, 0.001)]
    for piece, offset in zip(pieces, (0, 0.03, 0.06)):
        piece.apply_translation([offset, 0, 0])
    multi = trimesh.util.concatenate(pieces)
    assert prepare_surface(MeshGeometry(multi.vertices, multi.faces)).measurements['after']['components'] == 3


def test_texture_seams_and_vertex_welding_preserve_face_varying_uvs(tmp_path, monkeypatch):
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (8, 8)).save(tile)
    monkeypatch.setattr(texturing, 'check_runtime', lambda runtime: {'revision': 'test'})
    vertices = np.array([[0.0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    vertex_map = np.array([0, 1, 2, 3, 0, 2])
    atlas_faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [4, 3, 5]])
    atlas_uv = np.arange(12, dtype=float).reshape(6, 2) / 12

    def fake_worker(args, **kwargs):
        work = Path(args[-1])
        np.savez(work / 'textured.npz', vertex_map=vertex_map, faces=atlas_faces, uv=atlas_uv)
        for name in ('base_color.png', 'roughness.png'):
            (work / name).write_bytes(tile.read_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(texturing.subprocess, 'run', fake_worker)
    result = texturing.texture_mesh(
        MeshGeometry(vertices, faces),
        TextureReference.load(tile),
        runtime=TextureRuntime(tmp_path),
        workspace=tmp_path / 'cache',
    )
    np.testing.assert_array_equal(result.mesh.vertices, vertices)
    np.testing.assert_array_equal(result.mesh.faces, faces)
    np.testing.assert_array_equal(result.mesh.uv, atlas_uv[atlas_faces])

    body = HumanBody(SegmentationImporter(np.ones((1, 1, 1)), {1: 'liver'}).to_anatomy_collection())
    body.anatomy.structures['liver'].mesh = result.mesh
    assert repair(body) == {'mesh_repairs': {}}
    stage = Usd.Stage.Open(str(body.export_to_usd(tmp_path / 'textured.usda')))
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath('/HumanBody/Anatomy/liver')).GetPrimvar('st')
    assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying
    np.testing.assert_allclose(np.asarray(st.Get()), atlas_uv[atlas_faces].reshape(-1, 2), atol=1e-7)

    # Welding a duplicate per-vertex seam at export keeps faceVarying UVs intact.
    dup_vertices = np.vstack([vertices, vertices[:1]])
    dup_faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [4, 3, 2]])
    uv = np.arange(24, dtype=float).reshape(4, 3, 2) / 24
    body.anatomy.structures['liver'].mesh = MeshGeometry(
        dup_vertices, dup_faces, uv, SurfaceMaterial(str(tile), str(tile))
    )
    manifest = yaml.safe_load(body.export_patient_twin(tmp_path / 'bundle').read_text())
    assert manifest['quality']['mesh_repairs'] == {'liver': {'welded_vertices': 1}}
    welded_stage = Usd.Stage.Open(str(tmp_path / 'bundle/patient_anatomy.usdc'))
    welded = UsdGeom.Mesh(welded_stage.GetPrimAtPath('/HumanBody/Anatomy/liver'))
    assert len(welded.GetPointsAttr().Get()) == 4
    np.testing.assert_allclose(np.asarray(UsdGeom.PrimvarsAPI(welded).GetPrimvar('st').Get()), uv.reshape(-1, 2))


def test_texture_cache_and_palette_matching(tmp_path, monkeypatch):
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (8, 8)).save(tile)
    reference = TextureReference.load(tile)
    monkeypatch.setattr(texturing, 'check_runtime', lambda runtime: {'revision': 'test'})
    calls = []

    def fake_worker(args, **kwargs):
        calls.append(args)
        work = Path(args[-1])
        with np.load(work / 'mesh.npz') as source:
            np.savez(work / 'textured.npz', vertex_map=np.arange(3), faces=source['faces'], uv=np.zeros((3, 2)))
        for name in ('base_color.png', 'roughness.png'):
            (work / name).write_bytes(tile.read_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(texturing.subprocess, 'run', fake_worker)
    mesh = MeshGeometry(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    kwargs = dict(runtime=TextureRuntime(tmp_path), workspace=tmp_path / 'cache')
    first = texturing.texture_mesh(mesh, reference, **kwargs)
    second = texturing.texture_mesh(mesh, reference, **kwargs)
    assert len(calls) == 1 and first.workspace == second.workspace
    texturing.texture_mesh(mesh, reference, TextureOptions(seed=43), **kwargs)
    assert len(calls) == 2
    np.savez(first.workspace / 'textured.npz', vertex_map=np.arange(3), faces=[[0, 2, 1]], uv=np.zeros((3, 2)))
    with pytest.raises(ValueError, match='source triangles'):
        texturing.texture_mesh(mesh, reference, **kwargs)

    values = np.tile(np.array([154, 115, 19], dtype=np.uint8), (9, 9, 1))
    values[0, 0] = [120, 90, 15]
    corrected, _ = match_tile_palette(Image.fromarray(values), Image.new('RGB', (9, 9), (230, 130, 110)))
    actual = np.asarray(corrected)
    np.testing.assert_allclose(np.median(actual.reshape(-1, 3), axis=0), [230, 130, 110], atol=1)
    assert np.all(actual[0, 0] < actual[4, 4])


def test_packaged_texture_defaults(tmp_path, monkeypatch):
    for name in (*CATALOG, 'bladder', 'left kidney', 'right kidney'):
        default_texture_reference(name).validate()
    assert default_texture_reference('colon').image.name == 'colon.png'
    assert default_texture_reference('small_bowel').metadata['selection']['default'] == 'bowel_serosa'
    with pytest.raises(ValueError, match='No default texture'):
        default_texture_reference('lung_fake')

    directory = default_texture_reference('heart').image.parent
    sources_doc = (directory / 'SOURCES.md').read_text(encoding='utf-8')
    for png in directory.glob('*.png'):
        assert f'`{png.name}`' in sources_doc
    records = json.loads((directory / 'defaults.json').read_text())
    assigned = [organ for names in records.values() for organ in names]
    assert len(assigned) == len(set(assigned)) and set(assigned) <= CATALOG.keys()
    for tile in records:
        with Image.open(directory / f'{tile}.png') as img:
            assert img.width == img.height

    lfs_pointer = tmp_path / 'pointer.png'
    lfs_pointer.write_bytes(b'version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 12\n')
    with pytest.raises(ValueError, match='Git LFS pointer'):
        TextureReference.load(lfs_pointer)

    seen_revisions = {}
    hf_stub = SimpleNamespace(
        hf_hub_download=lambda repo, filename, *, revision=None: seen_revisions.setdefault(repo, revision),
        try_to_load_from_cache=lambda repo, name, *, revision=None: (
            None if revision == _trellis.MODEL_REVISIONS[repo] else pytest.fail(repo)
        ),
    )
    monkeypatch.setitem(sys.modules, 'huggingface_hub', hf_stub)
    monkeypatch.setitem(sys.modules, 'huggingface_hub.utils', SimpleNamespace(GatedRepoError=RuntimeError))
    _trellis.require_model_access()
    identity = _trellis.cache_identity(tmp_path)
    assert seen_revisions == _trellis.MODEL_REVISIONS == identity['revisions']
    assert all(len(sha) == 40 for sha in seen_revisions.values())


def test_persistent_texture_worker_protocol_and_crash_diagnostics(tmp_path, monkeypatch):
    stub = tmp_path / 'fake_worker.py'
    loads = tmp_path / 'loads.txt'
    stub.write_text(f"""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

assert sys.argv[1] == '--serve'
proto_fd = os.dup(1)
os.dup2(2, 1)
print('noisy startup stdout')
Path({str(loads)!r}).open('a').write('load\\n')
with os.fdopen(proto_fd, 'w', buffering=1, encoding='utf-8') as proto:
    proto.write(json.dumps({{'ready': True}}) + '\\n')
    for raw in sys.stdin:
        work = Path(json.loads(raw)['work'])
        if (work / 'crash').exists():
            sys.stderr.write('CUDA fatal error before redirect\\n')
            sys.stderr.flush()
            sys.exit(1)
        (work / 'texture.log').write_text(f'textured {{work.name}}\\n')
        with np.load(work / 'mesh.npz') as arr:
            verts, faces = arr['vertices'], arr['faces']
        np.savez(work / 'textured.npz', vertex_map=np.arange(len(verts)), faces=faces, uv=np.zeros((len(verts), 2)))
        Image.new('RGB', (4, 4), (120, 80, 70)).save(work / 'base_color.png')
        Image.new('L', (4, 4), 100).save(work / 'roughness.png')
        proto.write(json.dumps({{'ok': True}}) + '\\n')
""")
    monkeypatch.setattr(texturing, 'WORKER', stub)
    runtime = TextureRuntime(checkout=tmp_path, timeout_s=30)
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (8, 8), (150, 90, 80)).save(tile)
    ref = TextureReference(tile, {'organ': 'test'})
    mesh_a = MeshGeometry(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    mesh_b = MeshGeometry(np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0]]), np.array([[0, 1, 2]]))
    cache = tmp_path / 'cache'

    with texturing.TextureWorker(runtime) as worker:
        assert worker._proc is None
        first = texturing.texture_mesh(mesh_a, ref, runtime=runtime, workspace=cache, identity={'v': 1}, worker=worker)
        second = texturing.texture_mesh(mesh_b, ref, runtime=runtime, workspace=cache, identity={'v': 1}, worker=worker)
        assert worker._proc is not None and worker._proc.poll() is None
    assert worker._proc is None and loads.read_text().splitlines() == ['load']
    assert (first.workspace / 'texture.log').is_file() and (second.workspace / 'texture.log').is_file()

    with texturing.TextureWorker(runtime) as cached_worker:
        texturing.texture_mesh(mesh_a, ref, runtime=runtime, workspace=cache, identity={'v': 1}, worker=cached_worker)
        assert cached_worker._proc is None

    crash_dir = tmp_path / 'attempt-crash'
    crash_dir.mkdir()
    (crash_dir / 'crash').touch()
    with texturing.TextureWorker(runtime) as crashing_worker:
        with pytest.raises(RuntimeError, match='CUDA fatal error before redirect'):
            crashing_worker.run(crash_dir)
        assert crashing_worker._proc is None
