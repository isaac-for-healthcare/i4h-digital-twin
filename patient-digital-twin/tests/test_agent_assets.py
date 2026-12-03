# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asset prepare/finalize contracts, CT-to-scene alignment, completion geometry gates, and Blender runtime."""
import asyncio
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
import yaml
from patient_digital_twin import HumanBody, SegmentationImporter
from patient_digital_twin.agent import (
    AgentOptions,
    AssetValidationError,
    blender,
    runtime,
    session,
)
from patient_digital_twin.agent.assets import finalize, prepare
from patient_digital_twin.agent.blender import _face_components
from patient_digital_twin.agent.completion import (
    SCAN_BOUNDARY_EXITS_FILE,
    validate_completion,
)
from patient_digital_twin.geometry import transform_points
from patient_digital_twin.scan_volume import from_array
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.ndimage import binary_dilation

_AFFINE = np.array([[0.0, 0.0007, 0, 0.03], [0.0005, 0, 0, -0.02], [0, 0, -0.0006, 0.08], [0, 0, 0, 1]])


@pytest.fixture
def asset(tmp_path):
    labels = np.zeros((100, 50, 90), np.uint8)
    labels[5:95, 15:35, 15:35] = 1
    labels[48:50, 24:26, 30:80] = 1
    affine = np.diag([0.0005, 0.0005, 0.0005, 1.0])
    affine[:3, 3] = [0.04, -0.02, 0.08]
    body = HumanBody(SegmentationImporter(labels, {1: 'aorta'}, affine_xyz_to_imaging_m=affine).to_anatomy_collection())
    body.attach_scan(from_array(labels, affine * np.array([1000, 1000, 1000, 1])[:, None], world_unit='mm'))
    body.extract_topology(spacing_m=0.0005)
    source = body.export_to_usd(tmp_path / 'patient.usdc')
    work = tmp_path / 'work'
    prepare(source, work)
    return source, work


def _aorta_body():
    labels = np.zeros((100, 50, 90), np.uint8)
    y, x = np.ogrid[:50, :90]
    labels[5:95] = (y - 25) ** 2 + (x - 45) ** 2 <= 8 ** 2
    body = HumanBody(
        SegmentationImporter(labels, {1: 'aorta'}, affine_xyz_to_imaging_m=_AFFINE).to_anatomy_collection()
    )
    body.attach_scan(
        from_array(labels.transpose(2, 1, 0), _AFFINE * np.array([1000, 1000, 1000, 1])[:, None], world_unit='mm')
    )
    return body


def _stage_with_mesh(organ: str, surface):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, f'/HumanBody/Anatomy/{organ}')
    mesh.CreatePointsAttr(surface.vertices.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(surface.faces))
    mesh.CreateFaceVertexIndicesAttr(surface.faces.ravel().tolist())
    return stage, str(mesh.GetPath())


def test_finalize_validates_edits_and_preserves_usd_contract(asset, tmp_path):
    source, work = asset
    before = source.read_bytes()

    # Edits that export mesh repair would alter bounce back as AssetValidationError.
    edited = Usd.Stage.Open(str(work / 'input.usdc'))
    mesh = UsdGeom.Mesh(edited.GetPrimAtPath('/HumanBody/Anatomy/aorta'))
    mesh.MakeInvisible()
    mesh.GetPointsAttr().Set([p + Gf.Vec3f(6, 0, 0) for p in mesh.GetPointsAttr().Get()])
    faces = list(mesh.GetFaceVertexIndicesAttr().Get())
    mesh.GetFaceVertexIndicesAttr().Set(faces + faces[:3])
    mesh.GetFaceVertexCountsAttr().Set([3] * (len(faces) // 3 + 1))
    edited.Export(str(work / 'edited.usdc'))
    with pytest.raises(AssetValidationError, match="would repair the edited mesh aorta: {'duplicate_faces': 1}"):
        finalize(work, tmp_path / 'repair-rejected')

    # Restore clean faces and validate workspace containment + image verification on textures.
    mesh.GetFaceVertexIndicesAttr().Set(faces)
    mesh.GetFaceVertexCountsAttr().Set([3] * (len(faces) // 3))
    texture = work / 'color.png'
    outside = tmp_path / 'outside.png'
    Image.new('RGB', (4, 4), (10, 20, 30)).save(outside)
    material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    shader = UsdShade.Shader.Define(edited, material.GetPath().AppendChild('Texture'))
    shader.CreateIdAttr('UsdUVTexture')
    file_input = shader.CreateInput('file', Sdf.ValueTypeNames.Asset)
    for escaped in (str(outside), '../outside.png'):
        file_input.Set(Sdf.AssetPath(escaped))
        edited.Export(str(work / 'edited.usdc'))
        with pytest.raises(ValueError, match='escapes workspace'):
            finalize(work, tmp_path / 'escaped-tex')

    file_input.Set(Sdf.AssetPath('color.png'))
    edited.Export(str(work / 'edited.usdc'))
    with pytest.raises(ValueError, match='Unresolved texture'):
        finalize(work, tmp_path / 'missing-tex')

    texture.write_bytes(b'not-an-image')
    with pytest.raises(ValueError, match='Invalid texture image'):
        finalize(work, tmp_path / 'invalid-tex')

    Image.new('RGB', (4, 4), (200, 40, 40)).save(texture)
    expected_bytes = texture.read_bytes()
    output = finalize(work, tmp_path / 'final')
    assert source.read_bytes() == before
    stage, original = Usd.Stage.Open(str(output)), Usd.Stage.Open(str(source))
    ct = '/HumanBody/Imaging/CT'
    for attr in original.GetPrimAtPath(ct).GetAttributes():
        assert stage.GetPrimAtPath(ct).GetAttribute(attr.GetName()).Get() == attr.Get()
    prim, old = stage.GetPrimAtPath('/HumanBody/Anatomy/aorta'), original.GetPrimAtPath('/HumanBody/Anatomy/aorta')
    assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Imageable(old).ComputeVisibility()
    np.testing.assert_allclose(
        prim.GetAttribute('centerline:points').Get(),
        np.asarray(old.GetAttribute('centerline:points').Get()) + [6, 0, 0],
        atol=1e-5,
    )
    bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    tex_attr = stage.GetPrimAtPath(bound.GetPath().AppendChild('Texture')).GetAttribute('inputs:file').Get()
    assert Path(tex_attr.resolvedPath).read_bytes() == expected_bytes

    # Deleted anatomy prims never publish.
    edited.RemovePrim('/HumanBody/Anatomy/aorta')
    edited.Export(str(work / 'edited.usdc'))
    with pytest.raises(ValueError, match='identity'):
        finalize(work, tmp_path / 'missing-out')


def test_bundle_finalization_regenerates_navigation_on_ct_grid(tmp_path):
    labels = np.zeros((30, 20, 25), np.uint8)
    labels[3:27, 8:13, 9:14] = 1
    labels[3:27, 8:13, 17:22] = 2
    body = HumanBody(SegmentationImporter(labels, {1: 'aorta', 2: 'inferior_vena_cava'}).to_anatomy_collection())
    body.attach_scan(from_array(labels.transpose(2, 1, 0), np.eye(4), world_unit='mm'))
    body.extract_topology()
    source = body.export_patient_twin(tmp_path / 'source', vessel_names=['aorta'])
    companion = body.export_to_usd(source.parent / 'human_body.usdc')
    (source.parent / 'view.png').write_bytes(b'stale')

    work = tmp_path / 'work'
    prepare(source, work)
    edited = Usd.Stage.Open(str(work / 'input.usdc'))
    mesh = UsdGeom.Mesh(edited.GetPrimAtPath('/HumanBody/Anatomy/aorta'))
    mesh.GetPointsAttr().Set([p + Gf.Vec3f(2, 0, 0) for p in mesh.GetPointsAttr().Get()])
    edited.Export(str(work / 'edited.usdc'))

    output = finalize(work, tmp_path / 'final')
    assert not (output.parent / 'view.png').exists()
    assert (output.parent / companion.name).is_file()
    np.testing.assert_allclose(np.load(output.parent / 'centerline_points.npy')[:, 0], 13.0, atol=1e-6)
    np.testing.assert_array_equal(
        np.load(output.parent / 'vessel_mask.npy'),
        np.roll(np.load(source.parent / 'vessel_mask.npy'), 2, axis=0),
    )

    manifest = yaml.safe_load(source.read_text())
    manifest['artifacts'].pop('vessel_regions')
    source.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match='no vessel_regions.yaml'):
        prepare(source, tmp_path / 'legacy-work')


@pytest.mark.parametrize('source_kind', ['usd', 'bundle'])
def test_ct_alignment_for_scan_guided_vessel(tmp_path, source_kind):
    body = _aorta_body()
    source = (
        body.export_patient_twin(tmp_path / 'bundle', vessel_names=['aorta'])
        if source_kind == 'bundle'
        else body.export_to_usd(tmp_path / 'patient.usdc')
    )
    work = tmp_path / 'scan-work'
    settings, _ = session.start(source, work, AgentOptions(task='complete', targets=('aorta',)))
    assert settings['scan_vessels'] == {'aorta': '/HumanBody/Anatomy/aorta'}

    stage = Usd.Stage.Open(str(work / 'input.usdc'))
    prim = stage.GetPrimAtPath('/HumanBody/Anatomy/aorta')
    world = transform_points(
        np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float),
        np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T,
    )
    points_m = world * UsdGeom.GetStageMetersPerUnit(stage)
    record = json.loads((work / 'ct.json').read_text())
    vessel = binary_dilation(np.load(work / 'ct.npy') > 0)
    idx = np.rint(transform_points(points_m, np.linalg.inv(record['array_index_to_blender_m']))).astype(int)
    inside = np.all((idx >= 0) & (idx < vessel.shape), axis=1)
    assert (inside & vessel[tuple(np.clip(idx, 0, np.array(vessel.shape) - 1).T)]).all()


def test_completion_geometry_and_scan_boundary_gates(tmp_path):
    affine = np.diag([0.001, 0.001, 0.001, 1.0]).tolist()
    bounds = {'shape': [100, 100, 100], 'array_index_to_scan': affine, 'array_index_to_blender_m': affine, 'tolerance_voxels': 3.0}

    # Pinched vertex splits into 2 face-manifold components in both Blender and trimesh checks.
    b1, b2 = trimesh.creation.box(extents=[0.01] * 3), trimesh.creation.box(extents=[0.01] * 3)
    b2.apply_translation(b1.vertices[0] - b2.vertices[0] + [0.02, 0.0, 0.0])
    b2.vertices[0] = b1.vertices[0]
    pinched = trimesh.util.concatenate([b1, b2])
    assert len(_face_components(np.asarray(pinched.vertices), np.asarray(pinched.faces))) == 2

    # Colon completion rejects handles (torus, chi=0) and accepts genus-0 spheres (chi=2).
    torus = trimesh.creation.torus(major_radius=0.02, minor_radius=0.005)
    stage_torus, target = _stage_with_mesh('colon', torus)
    colon_cfg = {'references': {'colon': {'target': target}}, 'completion': {'require_connected': True, 'require_colon_shape': True}}
    with pytest.raises(ValueError, match='repair holes/handles'):
        validate_completion(stage_torus, colon_cfg)
    stage_sphere, _ = _stage_with_mesh('colon', trimesh.creation.icosphere(subdivisions=2, radius=0.02))
    validate_completion(stage_sphere, colon_cfg)

    # Scan-boundary exit allows multiple pieces only when every piece overlaps a shared CT boundary face.
    left = trimesh.creation.icosphere(subdivisions=2, radius=0.008)
    left.apply_translation([0.03, 0.05, 0.009])
    right = trimesh.creation.icosphere(subdivisions=2, radius=0.008)
    right.apply_translation([0.07, 0.05, 0.009])
    stage_two, _ = _stage_with_mesh('colon', trimesh.util.concatenate([left, right]))
    bounded_cfg = {**colon_cfg, 'scan_bounds': bounds}
    with pytest.raises(ValueError, match='mark_scan_boundary_clipped'):
        validate_completion(stage_two, bounded_cfg, workspace=tmp_path)

    (tmp_path / SCAN_BOUNDARY_EXITS_FILE).write_text(json.dumps({'colon': {'reason': 'Exits inferior CT boundary k_lo.'}}))
    validate_completion(stage_two, bounded_cfg, workspace=tmp_path)

    stray = trimesh.creation.icosphere(subdivisions=1, radius=0.004)
    stray.apply_translation([0.05, 0.05, 0.05])
    stage_stray, _ = _stage_with_mesh('colon', trimesh.util.concatenate([left, right, stray]))
    with pytest.raises(ValueError, match=r'interior component\(s\)'):
        validate_completion(stage_stray, bounded_cfg, workspace=tmp_path)


def test_blender_installer_hash_and_cache(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:xz') as package:
        info = tarfile.TarInfo(f'blender-{runtime.BLENDER_VERSION}-linux-x64/blender')
        data = f'#!/bin/sh\necho "Blender {runtime.BLENDER_VERSION}"\n'.encode()
        info.size, info.mode = len(data), 0o755
        package.addfile(info, io.BytesIO(data))
    payload = archive.getvalue()

    (tmp_path / 'real').mkdir()
    (tmp_path / 'cache').symlink_to(tmp_path / 'real')
    monkeypatch.delenv('BLENDER_EXECUTABLE', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    monkeypatch.setattr(runtime.shutil, 'which', lambda _: None)
    monkeypatch.setattr(runtime.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(runtime.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(runtime.urllib.request, 'urlopen', lambda *a, **kw: io.BytesIO(payload))

    monkeypatch.setattr(runtime, 'BLENDER_SHA256', '0' * 64)
    with pytest.raises(ValueError, match='SHA-256'):
        runtime.install_blender()

    monkeypatch.setattr(runtime, 'BLENDER_SHA256', hashlib.sha256(payload).hexdigest())
    installed = runtime.install_blender()
    monkeypatch.setattr(runtime.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('Redownloaded cached Blender'))
    assert runtime.find_blender() == installed


def test_blender_finds_the_python_beside_it_first(tmp_path, monkeypatch):
    # NVBug 7194335: a system-Python Blender adopts the first python3.X on PATH (an active venv, a uv-managed
    # Python) and loses its own packages, so Blender's own folder must come first.
    system = tmp_path / 'usr/bin'
    system.mkdir(parents=True)
    (system / 'blender').write_text('')
    venv = tmp_path / '.venv/bin'
    venv.mkdir(parents=True)
    uv_python = tmp_path / 'home/.local/bin'
    uv_python.mkdir(parents=True)
    monkeypatch.setenv('PATH', os.pathsep.join([str(venv), str(uv_python), str(system)]))
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(runtime, '_responding', lambda *_: False)
    monkeypatch.setattr(runtime, 'find_blender', lambda: str(system / 'blender'))
    monkeypatch.setattr(runtime.subprocess, 'run', lambda *a, **kw: None)
    launched = {}

    @runtime.contextlib.contextmanager
    def running(command, env, workspace):
        launched.update(command=command, env=env)
        yield 1234

    monkeypatch.setattr(runtime, '_running_blender', running)
    with runtime.blender_session(tmp_path / 'mcp', {}, 'auto'):
        pass
    assert launched['env']['PATH'].split(os.pathsep) == [str(system.resolve()), str(venv), str(uv_python)]
    assert launched['command'][0] == str(system / 'blender')


def test_real_blender_roundtrip_and_virtual_desktop(asset, tmp_path, monkeypatch):
    blender = os.environ.get('I4H_TEST_BLENDER')
    if not blender:
        pytest.skip('Set I4H_TEST_BLENDER to exercise Blender import/export and virtual desktop MCP')
    from patient_digital_twin.agent import blender as worker

    source, work = asset
    script = tmp_path / 'edit.py'
    script.write_text(f"""exec(compile(open({worker.__file__!r}).read(), {worker.__file__!r}, 'exec'))
open_asset({str(work)!r})
import bpy
obj = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
obj.location.x += 0.001
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project()
bpy.ops.object.mode_set(mode='OBJECT')
check_asset({str(work)!r})
export_asset({str(work)!r})
open_checkpoint({str(work)!r})
export_asset({str(work)!r})
""")
    subprocess.run(
        [blender, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(script)],
        check=True,
        capture_output=True,
        text=True,
    )
    output = finalize(work, tmp_path / 'final')
    out_stage, src_stage = Usd.Stage.Open(str(output)), Usd.Stage.Open(str(source))
    prim = out_stage.GetPrimAtPath('/HumanBody/Anatomy/aorta')
    old = src_stage.GetPrimAtPath('/HumanBody/Anatomy/aorta')
    delta = np.asarray(prim.GetAttribute('points').Get()) - np.asarray(old.GetAttribute('points').Get())
    np.testing.assert_allclose(delta, np.broadcast_to([1.0, 0.0, 0.0], delta.shape), atol=1e-4)

    if importlib.util.find_spec('mcp') is None:
        return
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    monkeypatch.setenv('BLENDER_EXECUTABLE', blender)
    monkeypatch.delenv('DISPLAY', raising=False)
    config = session.mcp_config()
    with runtime.blender_session(tmp_path / 'mcp', config, 'virtual') as connection:
        ready = json.loads((tmp_path / 'mcp/blender-ready.json').read_text())

        async def check_mcp():
            async with stdio_client(StdioServerParameters(**connection)) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    res = await client.call_tool('look', {'mode': 'viewport', 'shading': 'solid', 'max_size': 128})
                    assert not res.isError

        asyncio.run(check_mcp())
    assert not runtime._responding('127.0.0.1', ready['port'])


def _fake_bpy(monkeypatch, import_properties):
    """A bpy whose usd_import has the given properties (None = Blender built without USD: no such operator)."""
    def operator(properties):
        def get_rna_type():
            if properties is None:
                raise KeyError('get_rna_type("WM_OT_usd_import") not found')
            return SimpleNamespace(properties=dict.fromkeys(properties))
        return SimpleNamespace(get_rna_type=get_rna_type)
    wm = SimpleNamespace(usd_import=operator(import_properties),
                         usd_export=operator(None if import_properties is None else blender.USD_EXPORT_OPTIONS))
    monkeypatch.setitem(sys.modules, 'bpy', SimpleNamespace(ops=SimpleNamespace(wm=wm),
                                                            app=SimpleNamespace(version_string='4.0.2')))


def test_blender_without_usd_is_refused_with_a_clear_error(monkeypatch):
    _fake_bpy(monkeypatch, None)
    with pytest.raises(RuntimeError, match='Blender 4.0.2 was built without USD import/export'):
        blender._check_usd_support()


def test_blender_usd_options_are_still_checked(monkeypatch):
    _fake_bpy(monkeypatch, blender.USD_IMPORT_OPTIONS)
    blender._check_usd_support()
    _fake_bpy(monkeypatch, ['import_visible_only'])
    with pytest.raises(RuntimeError, match='lacks required USD options'):
        blender._check_usd_support()
