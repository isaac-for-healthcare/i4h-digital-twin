# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PatientWorkflow end-to-end contracts, centerline retention, and checkpoint recovery."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml
from patient_digital_twin import (
    AgentOptions,
    AnatomicalStructure,
    CenterlineGraph,
    HumanBody,
    Kind,
    MeshGeometry,
    PatientWorkflow,
    SegmentationImporter,
    SurfaceMaterial,
    TextureReference,
    TextureResult,
    TextureRuntime,
    workflow,
)
from patient_digital_twin._workflow_checkpoint import (
    Checkpoint,
    load_body,
    save_body,
)
from patient_digital_twin.agent import __main__ as agent_cli
from patient_digital_twin.agent import session
from patient_digital_twin.agent.assets import finalize
from patient_digital_twin.scan_volume import from_array
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom


@pytest.fixture(autouse=True)
def texture_identity(monkeypatch):
    monkeypatch.setattr(workflow, 'check_runtime', lambda runtime: {'revision': 'test'})


@pytest.fixture
def patient():
    labels = np.zeros((32, 26, 30), np.uint8)
    labels[4:28, 8:13, 7:12] = 1
    labels[4:28, 8:13, 19:24] = 2
    hu = np.where(labels.transpose(2, 1, 0), 100, -1000).astype(np.float32)
    scan = from_array(hu, np.eye(4), world_unit='mm', world_frame='RAS')
    body = HumanBody(
        SegmentationImporter(
            labels, {1: 'aorta', 2: 'inferior_vena_cava'}, affine_xyz_to_imaging_m=scan.ijk_to_ras_m
        ).to_anatomy_collection()
    )
    body.attach_scan(scan, source_path='patient/ct.nii.gz')
    body.anatomy.structures['spleen'] = AnatomicalStructure('spleen', Kind.ORGAN)
    body.extract_topology(spacing_m=0.0005)
    return body


def test_workflow_bundle_and_usd_contract(patient, tmp_path, monkeypatch):
    original_aorta = patient.anatomy.structures['aorta'].mesh.vertices.copy()
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (4, 4), 'red').save(tile)
    events = []

    def edit(workspace, settings, output, options, **kwargs):
        events.append('agent')
        stage = Usd.Stage.Open(str(workspace / 'input.usdc'))
        mesh = UsdGeom.Mesh.Get(stage, '/HumanBody/Anatomy/aorta')
        mesh.GetPointsAttr().Set([p + Gf.Vec3f(2, 0, 0) for p in mesh.GetPointsAttr().Get()])
        # Reflected left-handed orientation from external DCCs is normalized back to right-handed.
        mesh.GetOrientationAttr().Set('leftHanded')
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        mesh.GetFaceVertexIndicesAttr().Set(faces[:, ::-1].ravel().tolist())
        stage.Export(str(workspace / 'edited.usdc'))
        finalize(workspace, output)

    def texture(mesh, reference, options, **kwargs):
        events.append('texture')
        uv = np.random.default_rng(0).random((len(mesh.faces), 3, 2))
        return TextureResult(
            MeshGeometry(mesh.vertices, mesh.faces, uv, SurfaceMaterial(str(tile), str(tile))),
            tmp_path,
            {'surface': 'adventitia'},
        )

    monkeypatch.setattr(session, 'run', edit)
    monkeypatch.setattr(workflow, 'texture_mesh', texture)

    vessels = ['aorta', 'inferior_vena_cava']
    ref = TextureReference(tile, {'surface': 'adventitia'})
    monkeypatch.delenv('I4H_ALLOW_BLENDER_CODE', raising=False)
    with pytest.raises(ValueError, match='allow-blender-code'):
        PatientWorkflow(cleanup=None, agent=AgentOptions(prompt='edit')).run(
            patient, tmp_path / 'blocked.usdc'
        )
    monkeypatch.setenv('I4H_ALLOW_BLENDER_CODE', '1')
    assert AgentOptions(prompt='edit', allow_blender_code=False).allow_blender_code is False
    result = PatientWorkflow(
        cleanup=None,
        agent=AgentOptions(prompt='edit'),
        default_textures=False,
        textures={name: ref for name in vessels},
        texture_runtime=TextureRuntime(tmp_path),
    ).run(patient, tmp_path / 'bundle', format='bundle', vessel_names=vessels)

    assert events == ['agent', 'texture', 'texture']
    np.testing.assert_array_equal(patient.anatomy.structures['aorta'].mesh.vertices, original_aorta)
    tile.unlink()  # Published bundle must be self-contained after source tile removal.

    manifest = yaml.safe_load(result.read_text())
    assert manifest['quality']['mesh_repairs'] == {}
    assert 'spleen' in manifest['anatomy']['missing_meshes']
    assert yaml.safe_load((result.parent / 'vessel_regions.yaml').read_text())['branches'] == {
        0: 'aorta',
        1: 'inferior_vena_cava',
    }
    assert set(np.load(result.parent / 'centerline_regions.npy').tolist()) == {0, 1}

    for filename in ('human_body.usdc', 'patient_anatomy.usdc'):
        stage = Usd.Stage.Open(str(result.parent / filename))
        assert bool(stage.GetPrimAtPath('/HumanBody/Imaging/CT')) == (filename == 'human_body.usdc')
        prim = stage.GetPrimAtPath('/HumanBody/Anatomy/aorta')
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar('st')
        assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying
        assets = [
            attr.Get()
            for p in stage.Traverse()
            for attr in p.GetAttributes()
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset and attr.Get()
        ]
        assert assets and all(Path(a.resolvedPath).is_file() and not Path(a.path).is_absolute() for a in assets)

    # Failed texturing or export leaves target unpublished without mutating input.
    monkeypatch.setattr(workflow, 'texture_mesh', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('gpu boom')))
    with pytest.raises(RuntimeError, match='gpu boom'):
        PatientWorkflow(textures={'aorta': ref}, texture_runtime=TextureRuntime(tmp_path)).run(
            patient, tmp_path / 'failed.usdc'
        )
    assert not (tmp_path / 'failed.usdc').exists()


def test_cleanup_skips_textured_meshes_and_preserves_supplied_centerlines(tmp_path, monkeypatch):
    labels = np.zeros((12, 12, 12), np.uint8)
    labels[2:10, 2:10, 2:10] = 1
    body = HumanBody(
        SegmentationImporter(labels, {1: 'aorta'}, affine_xyz_to_imaging_m=np.diag([0.001, 0.001, 0.001, 1.0]))
        .to_anatomy_collection()
    )
    tile = tmp_path / 'tile.png'
    tile.write_bytes(b'png')
    mesh = body.anatomy.structures['aorta'].mesh
    body.anatomy.structures['aorta'].centerline = CenterlineGraph(
        points=np.array([[0.006, 0.006, 0.006], [0.008, 0.006, 0.006]]),
        radii=np.array([0.004, 0.004]),
        edges=np.array([[0, 1]]),
    )
    monkeypatch.setattr(HumanBody, 'extract_topology', lambda self, **kw: (_ for _ in ()).throw(RuntimeError('empty')))

    body.anatomy.structures['aorta'].mesh = MeshGeometry(
        mesh.vertices, mesh.faces, np.zeros((len(mesh.faces), 3, 2)), SurfaceMaterial(str(tile), str(tile))
    )
    output = PatientWorkflow().run(body, tmp_path / 'patient.usdc')
    report = json.loads((tmp_path / 'patient.usdc.assets/workflow.json').read_text())
    assert report['cleanup']['aorta'] == {'skipped': 'already_textured'}
    out_stage = Usd.Stage.Open(str(output))
    assert len(out_stage.GetPrimAtPath('/HumanBody/Anatomy/aorta').GetAttribute('centerline:points').Get()) == 2

    # Speckled textured mesh whose tiny island would be dropped by repair fails fast before misplacing UVs.
    speckled = trimesh.util.concatenate([
        trimesh.creation.icosphere(subdivisions=3, radius=0.03),
        trimesh.creation.box(extents=[0.002] * 3).apply_translation([0.05, 0, 0]),
    ])
    body.anatomy.structures['aorta'].mesh = MeshGeometry(
        speckled.vertices, speckled.faces, np.zeros((len(speckled.faces), 3, 2)), SurfaceMaterial(str(tile), str(tile))
    )
    with pytest.raises(ValueError, match='removed triangles from textured structures'):
        PatientWorkflow(cleanup=None).run(body, tmp_path / 'bad.usdc')


def test_checkpoint_body_roundtrip(patient, tmp_path):
    structure = patient.anatomy.structures['aorta']
    structure.local_to_world[:3, 3] = [0.1, 0.2, 0.3]
    structure.enabled = False
    structure.mesh.uv = np.zeros((len(structure.mesh.faces), 3, 2))
    structure.mesh.material = SurfaceMaterial('base.png', 'rough.png', 0.4)

    save_body(patient, tmp_path / 'snapshot')
    restored = load_body(tmp_path / 'snapshot')
    other = restored.anatomy.structures['aorta']
    assert other.enabled is False and other.mesh.material == structure.mesh.material
    for attr in ('vertices', 'faces', 'uv'):
        np.testing.assert_array_equal(getattr(other.mesh, attr), getattr(structure.mesh, attr))
    np.testing.assert_array_equal(other.local_to_world, structure.local_to_world)
    np.testing.assert_array_equal(other.centerline.radii, structure.centerline.radii)
    np.testing.assert_array_equal(restored.imaging.scan.values, patient.imaging.scan.values)


def test_workflow_resume_recovers_agent_and_texture_stages(patient, tmp_path, monkeypatch):
    external_ref = tmp_path / 'aorta_ref.glb'
    external_ref.write_bytes(b'glb')
    counts = {'cleanup': 0, 'agent': 0, 'texture': 0}
    orig_cleanup = workflow.prepare_surface

    def clean(*args):
        counts['cleanup'] += 1
        return orig_cleanup(*args)

    fresh_flags = []

    def run_agent(workspace, settings, output, options, *, fresh, **kwargs):
        counts['agent'] += 1
        fresh_flags.append(fresh)
        if counts['agent'] == 1:
            # Fails before Blender ever writes edited.blend.
            raise RuntimeError('Blender startup failed')
        if counts['agent'] == 2:
            # Opens input.usdc fresh, writes a .blend checkpoint, then interrupts mid-edit.
            (workspace / 'edited.blend').touch()
            raise RuntimeError('agent interrupted')
        assert options.token_budget == 200000
        output.mkdir()
        shutil.copy2(workspace / 'original.usdc', output / 'input.usdc')

    def run_texture(mesh, reference, options, **kwargs):
        counts['texture'] += 1
        if counts['texture'] == 1:
            raise RuntimeError('texture interrupted')
        return TextureResult(mesh, tmp_path, {'completed': True})

    monkeypatch.setattr(workflow, 'prepare_surface', clean)
    monkeypatch.setattr(session, 'run', run_agent)
    monkeypatch.setattr(workflow, 'texture_mesh', run_texture)

    tile = tmp_path / 'tile.png'
    Image.new('RGB', (4, 4)).save(tile)
    pipeline = PatientWorkflow(
        agent=AgentOptions(
            task='complete',
            anatomy_references={'aorta': external_ref},
            allow_blender_code=True,
        ),
        default_textures=False,
        textures={'aorta': TextureReference(tile, {})},
        texture_runtime=TextureRuntime(tmp_path),
        workspace=tmp_path / 'work',
    )
    with pytest.raises(RuntimeError, match='Blender startup failed'):
        pipeline.run(patient, tmp_path / 'out.usdc')
    external_ref.unlink()  # Workspace copy in agent/references/aorta/reference.glb must suffice on resume.
    run_dir = next((tmp_path / 'work').glob('run-*'))
    assert not (run_dir / 'agent/edited.blend').exists()

    # Resume 1 restarts fresh from retained input.usdc (no edited.blend), then saves edited.blend and fails.
    with pytest.raises(RuntimeError, match='agent interrupted'):
        PatientWorkflow.resume(run_dir)
    assert (run_dir / 'agent/edited.blend').is_file()

    # Resume 2 reopens edited.blend (fresh=False), finishes agent, then fails in texturing; Resume 3 finishes texturing.
    with pytest.raises(RuntimeError, match='texture interrupted'):
        PatientWorkflow.resume(run_dir, agent_overrides={'token_budget': 200000})
    output = PatientWorkflow.resume(run_dir)
    assert output.is_file()
    assert fresh_flags == [True, True, False]
    assert counts == {'cleanup': 2, 'agent': 3, 'texture': 2}
    assert PatientWorkflow.resume(run_dir) == output and counts['texture'] == 2

    # Standalone agent CLI resume also restarts from input.usdc when edited.blend was never saved.
    standalone_in = patient.export_to_usd(tmp_path / 'standalone.usdc')
    standalone_ws = tmp_path / 'standalone-ws'
    session.start(standalone_in, standalone_ws, AgentOptions(prompt='Refine aorta'))
    cli_fresh = []
    monkeypatch.setattr(
        session, 'run', lambda ws, s, out, opt, *, fresh, **kw: cli_fresh.append(fresh) or out.mkdir()
    )
    assert agent_cli.main([
        'resume', '--workspace', str(standalone_ws), '--output', str(tmp_path / 'cli-out'),
        '--backend', 'codex', '--allow-blender-code',
    ]) == 0
    assert cli_fresh == [True]

    # Incompatible checkpoint schema version is refused explicitly.
    bad = tmp_path / 'bad-run'
    bad.mkdir()
    Checkpoint.create(bad, patient, {}, stage='textures')
    state = json.loads((bad / 'pipeline.json').read_text())
    (bad / 'pipeline.json').write_text(json.dumps({**state, 'schema_version': 1}))
    with pytest.raises(ValueError, match='schema 1, expected 2'):
        PatientWorkflow.resume(bad)
