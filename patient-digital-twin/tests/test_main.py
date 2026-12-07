# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import sys

import nibabel as nib
import numpy as np
import pytest
from patient_digital_twin import __main__ as main
from patient_digital_twin.importers import _supported as selected_labels
from patient_digital_twin.importers import segmentation_anatomy


def test_named_selection_uses_native_ids_and_limits_meshes():
    image = nib.Nifti1Image(np.full((5, 5, 8), 6, np.uint8), np.eye(4))
    anatomy = segmentation_anatomy(image, {6: "aorta", 12: "liver"}, names=["aorta"])
    assert set(anatomy.structures) == {"aorta"}
    assert not anatomy.structures["aorta"].is_empty
    assert selected_labels({6: "aorta", 12: "liver"}, ["aorta"]) == {6: "aorta"}
    with pytest.raises(ValueError, match="Unsupported"):
        selected_labels({12: "liver"}, ["aorta"])


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "requires --input"),
        ({"classes": ["not_anatomy"]}, "Unknown"),
        ({"classes": []}, "at least one"),
        ({"source": "nvgenerate", "input": "ct.nii.gz"}, "omit --input"),
        ({"source": "nvgenerate", "modality": "MR"}, "CT only"),
        ({"input": "ct.nii.gz", "demographics": {"bmi": 30}}, "nvgenerate only"),
        ({"input": "ct.nii.gz", "seed": 3}, "nvgenerate only"),
        ({"input": "ct.nii.gz", "save_mem": False}, "nvgenerate only"),
        ({"source": "nvgenerate", "demographics": {"height": 180}}, "height"),
        ({"input": "ct.nii.gz", "allow_disconnected_centerline": True}, "bundle output only"),
    ],
)
def test_invalid_arguments_fail_before_model(options, message, tmp_path):
    args = {
        "source": "nvsegment",
        "classes": ["aorta"],
        "output": tmp_path / "patient.usdc",
    }
    args.update(options)
    with pytest.raises(ValueError, match=message):
        main.run_pipeline(**args)


def test_cli_parses_demographics_and_seed(tmp_path):
    args = vars(main.parser().parse_args([
        "--source", "nvgenerate", "--classes", "aorta", "--output", str(tmp_path / "p.usdc"),
        "--demographics", "age=55", "sex=F", "BMI=31.5", "--seed", "7",
    ]))
    assert args["demographics"] == [("age", 55.0), ("sex", "F"), ("bmi", 31.5)] and args["seed"] == 7
    assert args["save_mem"] is True  # Upstream's CT decode unless --no-save-mem (NVBug 7201623).
    assert main.demographic("weight = 72") == ("weight", 72.0)
    for bad in ("bmi", "bmi=", "=3", "age=old"):
        with pytest.raises(main.argparse.ArgumentTypeError):
            main.demographic(bad)


def test_nvgenerate_passes_demographics_and_seed(monkeypatch, tmp_path):
    seen = {}

    def generate(self, *, names):
        seen.update(demographics=self.demographics, seed=self._fixed_seed, names=names, save_mem=self.save_mem)
        raise RuntimeError("stop after configuration")

    monkeypatch.setattr(main.NVGenerateImporter, "to_anatomy_collection", generate)
    with pytest.raises(RuntimeError, match="stop after configuration"):
        main.run_pipeline(source="nvgenerate", classes=["aorta"], output=tmp_path / "p.usdc",
                          demographics=[("sex", "F"), ("bmi", 31.5)], seed=7)
    assert seen == {"demographics": [["sex", "F"], ["bmi", 31.5]], "seed": 7, "names": ("aorta",), "save_mem": True}
    # NVBug 7201623: the CLI's --no-save-mem reaches the importer.
    with pytest.raises(RuntimeError, match="stop after configuration"):
        main.main(["--source", "nvgenerate", "--classes", "aorta", "--output", str(tmp_path / "q.usdc"),
                   "--no-save-mem"])
    assert seen["save_mem"] is False


@pytest.mark.parametrize("modality", ["CT", "MR"])
def test_nvsegment_to_real_usd(monkeypatch, tmp_path, modality):
    pytest.importorskip("pxr")
    from pxr import Usd

    ct = tmp_path / "ct.nii.gz"
    image = nib.Nifti1Image(np.full((9, 9, 16), 100, np.float32), np.eye(4))
    nib.save(image, ct)

    def segment(self, *, names):
        assert names == ("liver",)
        assert self.python_executable == sys.executable
        return segmentation_anatomy(
            nib.Nifti1Image(np.ones(image.shape, np.uint8), image.affine),
            {1: "liver"},
            names=names,
        )

    monkeypatch.setattr(main.NVSegmentImporter, "to_anatomy_collection", segment)
    output = main.run_pipeline(
        source="nvsegment",
        input=ct,
        classes=["liver"],
        output=tmp_path / "patient.usdc",
        modality=modality,
    )
    stage = Usd.Stage.Open(str(output))
    names = [p.GetCustomDataByKey("anatomy:name") for p in stage.Traverse()]
    assert "liver" in names and "aorta" not in names
    assert bool(stage.GetPrimAtPath("/HumanBody/Imaging/CT")) == (modality == "CT")


def test_bundle_centerline_uses_ct_grid_and_stores_structure_graph(monkeypatch, tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("vtk")
    import yaml

    shape = (25, 25, 41)
    x, y, z = np.indices(shape)
    mask = (((x - 12) ** 2 + (y - 12) ** 2 < 25) & (z > 3) & (z < 37)).astype(np.uint8)
    image = nib.Nifti1Image(
        np.where(mask, 300, 40).astype(np.float32), np.diag([1.0, 1.0, 2.0, 1.0])
    )
    ct = tmp_path / "ct.nii.gz"
    nib.save(image, ct)
    anatomy = segmentation_anatomy(
        nib.Nifti1Image(mask, image.affine), {1: "aorta"}, names=["aorta"]
    )
    monkeypatch.setattr(
        main.NVSegmentImporter, "to_anatomy_collection", lambda self, **kw: anatomy
    )
    args = main.parser().parse_args(
        [
            "--source",
            "nvsegment",
            "--input",
            str(ct),
            "--classes",
            "aorta",
            "--output",
            str(tmp_path / "bundle"),
            "--format",
            "bundle",
        ]
    )
    path = main.run_pipeline(**vars(args))
    hu = np.load(path.parent / "volume.npy")
    np.testing.assert_array_equal(
        np.sort(hu.ravel()), np.sort(image.get_fdata().ravel())
    )
    assert not (path.parent / "mu_volume.npy").exists()
    manifest = yaml.safe_load(path.read_text())
    assert manifest["patient_id"] == tmp_path.name
    assert manifest["schema_version"] == 2
    assert "attenuation_volume" not in manifest["artifacts"]
    for relative in manifest["artifacts"].values():
        assert (path.parent / relative).is_file()
    graph = anatomy.structures["aorta"].centerline
    assert len(graph.points) > 2
    points = np.load(path.parent / "centerline_points.npy")
    np.testing.assert_allclose(points[:, :2], 12.0, atol=2)
    assert points[:, 2].min() > 6 and points[:, 2].max() < 74
    assert np.load(path.parent / "centerline_radii.npy").min() > 0
    assert manifest["coordinate_frame"] == "RAS"
    assert "centerlines" not in manifest

    # Navigation uses the final CT-grid mask, even when local graphs exist.
    from scipy.ndimage import distance_transform_edt

    metadata = yaml.safe_load((path.parent / "volume.yaml").read_text())["output"]
    affine = np.asarray(metadata["array_index_to_world"])
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    origin = affine[:3, 3]
    voxel_xyz = (points - origin) / spacing
    np.testing.assert_allclose(voxel_xyz, np.rint(voxel_xyz), atol=1e-6)
    indices = np.rint(voxel_xyz).astype(int)
    final_mask = np.load(path.parent / "vessel_mask.npy")
    assert final_mask[tuple(indices.T)].all()
    distances = distance_transform_edt(final_mask, sampling=spacing)
    np.testing.assert_array_equal(
        np.load(path.parent / "centerline_radii.npy"),
        distances[tuple(indices.T)].astype(np.float32),
    )
    edges = np.load(path.parent / "centerline_edges.npy")
    assert len(edges) == len(points) - 1  # One unbranched tube.
    neighbor_offsets = np.abs(indices[edges[:, 1]] - indices[edges[:, 0]])
    assert (neighbor_offsets.max(axis=1) == 1).all()
    # The structure-local graph is stored once, on its USD prim, in scan units.
    from pxr import Usd

    stage = Usd.Stage.Open(str(path.parent / manifest["artifacts"]["anatomy_usd"]))
    prim = stage.GetPrimAtPath(manifest["anatomy"]["structures"]["aorta"]["prim_path"])
    np.testing.assert_allclose(
        prim.GetAttribute("centerline:points").Get(), graph.points * 1000, rtol=1e-6
    )
    np.testing.assert_array_equal(prim.GetAttribute("centerline:edges").Get(), graph.edges)


def _two_piece_aorta(monkeypatch, tmp_path, disconnected=True):
    """A CT whose aorta mask is one tube, or two tubes beyond the 5 mm gap repair."""
    mask = np.zeros((45, 25, 45), np.uint8)
    mask[8:13, 9:14, 4:40] = 1
    if disconnected:
        mask[28:33, 9:14, 4:40] = 1  # A second substantial piece, beyond the 5 mm gap repair.
    affine = np.eye(4)
    ct = tmp_path / "ct.nii.gz"
    nib.save(nib.Nifti1Image(np.where(mask, 300, 40).astype(np.float32), affine), ct)
    anatomy = segmentation_anatomy(nib.Nifti1Image(mask, affine), {1: "aorta"}, names=["aorta"])
    monkeypatch.setattr(main.NVSegmentImporter, "to_anatomy_collection", lambda self, **kw: anatomy)
    return ct


@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("disconnected", [False, True])
def test_bundle_pipeline_requires_connected_navigation(monkeypatch, tmp_path, capsys, refined, disconnected):
    """NVBug 7198901: segmentation success must not publish an unusable navigation bundle."""
    pytest.importorskip("vtk")
    pytest.importorskip("pxr")
    import yaml
    from patient_digital_twin.workflow import PatientWorkflow

    ct = _two_piece_aorta(monkeypatch, tmp_path, disconnected)
    output = tmp_path / "bundle"
    workflow = PatientWorkflow(cleanup=None, default_textures=False) if refined else None
    options = dict(source="nvsegment", input=ct, classes=["aorta"], format="bundle",
                   output=output, workflow=workflow)
    if disconnected:
        with pytest.raises(ValueError, match=r"aorta is disconnected \(2 components\).*legacy catheter solver") as error:
            main.run_pipeline(**options)
        # Python callers are told the keyword, not only the CLI flag.
        assert "allow_disconnected_centerline=True for run_pipeline" in str(error.value)
        assert "require_connected_centerline=False" in str(error.value)
        assert not output.exists()
        assert not list(tmp_path.glob(".patient-twin-*"))
        if not refined:
            with pytest.raises(SystemExit) as failure:
                main.main(["--source", "nvsegment", "--input", str(ct), "--classes", "aorta",
                           "--format", "bundle", "--output", str(output)])
            assert failure.value.code == 2
            error = capsys.readouterr().err
            assert "2 components" in error and "No patient-twin bundle was published" in error
            assert "--allow-disconnected-centerline" in error
            assert "Traceback" not in error
            assert not output.exists()
    else:
        manifest = main.run_pipeline(**options)
        assert yaml.safe_load(manifest.read_text())["quality"]["centerline_components"] == 1


@pytest.mark.parametrize("refined", [False, True])
def test_bundle_pipeline_can_publish_a_disconnected_navigation_graph(monkeypatch, tmp_path, capsys, refined):
    """NVBug 7198901: --allow-disconnected-centerline publishes the bundle, warns and records the count.

    i4h-workflows builds the legacy solver's vessel wall from the piece the catheter route runs
    through, so a guide subject such as s0058 (two centerline pieces) must still build.
    """
    pytest.importorskip("vtk")
    pytest.importorskip("pxr")
    import json

    import yaml

    ct = _two_piece_aorta(monkeypatch, tmp_path)
    output = tmp_path / "bundle"
    argv = ["--source", "nvsegment", "--input", str(ct), "--classes", "aorta", "--format", "bundle",
            "--output", str(output), "--allow-disconnected-centerline"]
    if refined:
        argv += ["--cleanup", "--workspace", str(tmp_path / "work")]
    assert main.main(argv) == 0
    captured = capsys.readouterr()
    manifest = output / "patient_twin.yaml"
    assert captured.out.strip().splitlines()[-1] == str(manifest)
    assert yaml.safe_load(manifest.read_text())["quality"]["centerline_components"] == 2
    assert "warning: navigation centerline for aorta has 2 components" in captured.err
    assert (output / "centerline_edges.npy").exists()
    if refined:
        # Resuming the run must not turn the check back on: the opt-out lives in the checkpoint.
        [state] = (tmp_path / "work").glob("run-*/pipeline.json")
        checkpoint = json.loads(state.read_text())
        assert checkpoint["export"]["require_connected_centerline"] is False
        # Re-run publication from the checkpoint into a new output: it publishes and warns again.
        state.write_text(json.dumps(dict(checkpoint, stage="export")))
        resumed = tmp_path / "resumed"
        assert main.main(["resume", "--workspace", str(state.parent), "--output", str(resumed)]) == 0
        captured = capsys.readouterr()
        assert captured.out.strip().splitlines()[-1] == str(resumed / "patient_twin.yaml")
        assert yaml.safe_load((resumed / "patient_twin.yaml").read_text())["quality"]["centerline_components"] == 2
        assert "warning: navigation centerline for aorta has 2 components" in captured.err


def test_cli_reports_an_unreadable_input_image_in_one_line(tmp_path, capsys):
    """An un-fetched Git LFS pointer in place of the CT ends in one error line, not a traceback."""
    ct = tmp_path / "ct.nii.gz"
    ct.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    argv = ["--source", "nvsegment", "--input", str(ct), "--classes", "aorta",
            "--format", "bundle", "--output", str(tmp_path / "out")]

    assert main.main(argv) == 1

    err = capsys.readouterr().err
    assert err.startswith("error: cannot read the input image:")
    assert "ct.nii.gz" in err
    assert "Git LFS" in err
    assert err.count("\n") == 1
    assert not (tmp_path / "out").exists()


def test_all_classes_imports_detected_structures(monkeypatch, tmp_path):
    image = nib.Nifti1Image(np.ones((9, 9, 9), np.uint8), np.eye(4))
    ct = tmp_path / 'ct.nii.gz'
    nib.save(image, ct)

    def segment(self, *, names):
        assert names is None
        return segmentation_anatomy(image, {1: 'aorta', 2: 'colon'})

    class CaptureWorkflow:
        def run(self, body, output, **kwargs):
            assert set(body.anatomy.structures) == {'aorta'}
            assert kwargs['vessel_names'] == ()
            return output

    monkeypatch.setattr(main.NVSegmentImporter, 'to_anatomy_collection', segment)
    output = main.run_pipeline(source='nvsegment', input=ct, classes=['all'],
                               format='bundle', output=tmp_path / 'all', workflow=CaptureWorkflow())
    assert output == tmp_path / 'all'
