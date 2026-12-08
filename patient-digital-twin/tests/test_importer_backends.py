# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Importer contracts; run pytest tests/test_importer_backends.py (no model downloads)."""

import inspect
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from patient_digital_twin import AnatomyCollection
from patient_digital_twin import importers as module
from patient_digital_twin.importers import (
    NVGenerateImporter,
    NVSegmentImporter,
    SimpleImporter,
    segmentation_anatomy,
)


def test_nvsegment_input_is_converted_to_millimeter_nifti():
    affine = np.diag([0.002, 0.003, 0.004, 1])
    affine[:3, 3] = [0.1, -0.2, 0.3]
    image = nib.Nifti1Image(np.zeros((3, 4, 5)), affine)
    image.header.set_xyzt_units("meter")
    converted = NVSegmentImporter(image).image
    expected = affine.copy()
    expected[:3] *= 1000
    np.testing.assert_allclose(converted.affine, expected)
    assert converted.header.get_xyzt_units()[0] == "mm"
    with pytest.raises(ValueError, match="finite 3D"):
        NVSegmentImporter(nib.Nifti1Image(np.full((2, 2, 2), np.nan), np.eye(4)))


def test_segmentation_filters_non_catalog_ids_and_keeps_missing_empty():
    mask = np.zeros((7, 7, 7), np.uint8)
    mask[1:3, 1:3, 1:3] = 5
    mask[4:6, 4:6, 4:6] = 90
    body = segmentation_anatomy(
        nib.Nifti1Image(mask, np.eye(4)), {5: "left kidney", 90: "unrelated", 62: "colon"}
    )
    assert isinstance(body, AnatomyCollection)
    assert set(body.structures) == {"kidney_left", "colon"}
    assert not body.structures["kidney_left"].is_empty
    assert body.structures["colon"].is_empty


@pytest.mark.parametrize("in_process", [True, False])
def test_generation_seed_ct_scan_and_catalog_import(monkeypatch, tmp_path, in_process):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "scripts/inference.py").write_text("")
    (tmp_path / "configs/label_dict.json").write_text(json.dumps({"colon": 62}))
    seeds = iter([12, 13])
    monkeypatch.setattr(module.secrets, "randbits", lambda bits: next(seeds))

    def run(command, **kwargs):
        assert json.loads(command[-1]) == {}  # No demographics or grid: upstream defaults.
        nib.save(
            nib.Nifti1Image(np.ones((3, 3, 3), np.uint8) * 62, np.eye(4)), command[-3]
        )

        nib.save(
            nib.Nifti1Image(np.full((3, 3, 3), 100, dtype=np.float32), np.eye(4)),
            command[-2],
        )

    monkeypatch.setattr(module.subprocess, "run", run)

    def generate(seed, output, ct_output, options):
        assert Path.cwd() == tmp_path
        run([seed, output, ct_output, options])

    monkeypatch.setattr(module, "_generate", generate)
    importer = NVGenerateImporter(source_root=tmp_path, python_executable=None if in_process else sys.executable)
    first = importer.to_anatomy_collection()
    assert importer.seed == 12 and not first.structures["colon"].is_empty
    importer.to_anatomy_collection()
    assert importer.seed == 13
    np.testing.assert_array_equal(importer.ct_scan.values_kji, np.full((3, 3, 3), 100))
    assert importer.ct_scan.metadata["source"]["seed"] == 13
    assert importer.ct_scan.metadata["source"]["demographics"] is None
    assert importer.ct_scan.metadata["source"]["commit"] is None  # Not a git checkout.
    np.testing.assert_array_equal(np.asanyarray(importer.label_image.dataobj), np.full((3, 3, 3), 62))


@pytest.mark.parametrize("in_process", [True, False])
def test_generation_with_demographics_seed_and_grid(monkeypatch, tmp_path, in_process):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "scripts/inference.py").write_text("")
    (tmp_path / "configs/label_dict.json").write_text(json.dumps({"colon": 62, "liver": 1}))
    monkeypatch.setattr(module.secrets, "randbits", lambda bits: pytest.fail("a fixed seed must be used"))
    monkeypatch.setattr(module, "_checkout_commit", lambda root: "0" * 40)
    calls = []

    def run(command, **kwargs):
        calls.append((command[-4], json.loads(command[-1])))
        nib.save(nib.Nifti1Image(np.ones((3, 3, 3), np.uint8), np.eye(4)), command[-3])
        nib.save(nib.Nifti1Image(np.full((3, 3, 3), 50, np.float32), np.eye(4)), command[-2])

    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(module, "_generate", lambda *args: run([*map(str, args)]))
    importer = NVGenerateImporter(
        source_root=tmp_path, python_executable=None if in_process else sys.executable,
        demographics={"bmi": np.float32(31), "sex": "f", "age": np.int64(64)}, seed=7, spacing=(1.9, 1.9, 2.5), output_size=(256, 256, 256),
    )
    with pytest.warns(UserWarning, match="tested with f6362e4d0bc5"):
        importer.to_anatomy_collection(names=["liver"])
        importer.to_anatomy_collection(names=["liver"])
    options = {"demographics": [["age", 64.0], ["sex", "F"], ["bmi", 31.0]],
               "spacing": [1.9, 1.9, 2.5], "output_size": [256, 256, 256]}
    assert calls == [("7", options)] * 2
    assert importer.seed == 7
    assert importer.ct_scan.metadata["source"]["demographics"] == {"age": 64.0, "sex": "F", "bmi": 31.0}
    assert importer.ct_scan.metadata["source"]["commit"] == "0" * 40


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_generation_keeps_upstream_save_mem_unless_turned_off(monkeypatch, machine):
    """NVBug 7201623: skipping MAISI's cache releases is an opt-in experiment on every host."""
    import platform

    monkeypatch.setattr(platform, "machine", lambda: machine)
    importer = NVGenerateImporter()
    assert importer.save_mem is True and importer.options == {}  # Upstream's default options.
    importer = NVGenerateImporter(save_mem=False)
    assert importer.save_mem is False and importer.options == {"save_mem": False}


@pytest.mark.parametrize(
    "options, message",
    [
        ({"save_mem": "no"}, "save_mem"),
        ({"save_mem": None}, "save_mem"),
        ({"demographics": {"height": 170}}, "not trained on height"),
        ({"demographics": {"bmi": 24, "weight": 70}}, "not both"),
        ({"demographics": {}}, "at least one"),
        ({"demographics": {"waist": 90}}, "Unsupported demographics"),
        ({"demographics": {"sex": "X"}}, "'M' or 'F'"),
        ({"demographics": {"age": -1}}, "positive finite"),
        ({"demographics": {"bmi": "24"}}, "positive finite"),
        ({"seed": 2**32}, "seed"),
        ({"seed": True}, "seed"),
        ({"spacing": (1.5, 1.5)}, "three positive"),
        ({"output_size": (256, 256, 0)}, "three positive"),
    ],
)
def test_generation_options_fail_before_inference(options, message):
    with pytest.raises(ValueError, match=message):
        NVGenerateImporter(**options)


def test_checkout_commit_reads_git_head(tmp_path):
    assert module._checkout_commit(tmp_path) is None
    git = pytest.importorskip("shutil").which("git")
    if git is None:
        pytest.skip("git is not installed")
    import subprocess

    subprocess.run([git, "init", "-q", str(tmp_path)], check=True)
    subprocess.run([git, "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q",
                    "--allow-empty", "-m", "c"], check=True)
    head = subprocess.run([git, "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert module._checkout_commit(tmp_path) == head.strip()


@pytest.mark.parametrize("in_process", [True, False])
def test_nvsegment_requests_supported_prompts_and_uses_output_ids(
    monkeypatch, tmp_path, in_process
):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/inference.json").write_text("{}")
    (tmp_path / "configs/label_dict.json").write_text(
        json.dumps(
            {
                "liver": {"index": 1, "datasets": ["CT"]},
                "colon": {"index": 62, "datasets": ["CT", "MRI"]},
                "unrelated": {"index": 90, "datasets": ["MRI"]},
            }
        )
    )
    def run(command, **kwargs):
        config = json.loads(
            Path(command[command.index("--config_file") + 1]).read_text()
        )
        assert config["everything_labels"] == [62]
        assert config["modality"] == "MRI_BODY"
        out = Path(config["output_dir"])
        out.mkdir()
        image = nib.load(config["input_dict"]["image"])
        nib.save(
            nib.Nifti1Image(np.full(image.shape, 62, np.uint8), image.affine),
            out / "image_segmentation.nii.gz",
        )

    monkeypatch.setattr(module.subprocess, "run", run)
    bundle = ModuleType("monai.bundle")

    def bundle_run(*, config_file, meta_file):
        assert Path.cwd() == tmp_path
        assert meta_file == str(tmp_path / "configs/metadata.json")
        run(["--config_file", config_file])

    bundle.run = bundle_run
    monkeypatch.setitem(sys.modules, "monai.bundle", bundle)
    importer = NVSegmentImporter(
        nib.Nifti1Image(np.zeros((3, 3, 3)), np.eye(4)),
        bundle_root=tmp_path,
        modality="MR",
        python_executable=None if in_process else sys.executable,
    )
    body = importer.to_anatomy_collection()
    assert not body.structures["colon"].is_empty and "liver" not in body.structures  # CT-only label


def test_simple_default_colon_and_explicit_placement(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    path = tmp_path / "cube.obj"
    trimesh.creation.box(extents=[0.1, 0.2, 0.3]).export(path)
    default = SimpleImporter({"colon": path}).to_anatomy_collection()
    assert default.body_to_imaging is None
    np.testing.assert_array_equal(default.structures["colon"].local_to_body, np.eye(4))
    assert set(default.structures) == {"colon"}
    matrix = np.eye(4)
    matrix[:3, 3] = [0.2, 0.3, 0.4]
    explicit = SimpleImporter(
        {"liver": path}, mesh_to_body={"liver": matrix}
    ).to_anatomy_collection()
    assert explicit.body_to_imaging is None
    np.testing.assert_allclose(
        explicit.structures["liver"].world_vertices.mean(0), matrix[:3, 3]
    )
    matrix[0, 0] = 2
    with pytest.raises(ValueError, match="rigid"):
        SimpleImporter(
            {"liver": path}, mesh_to_body={"liver": matrix}
        ).to_anatomy_collection()


def test_simple_rejects_unsupported_formats(tmp_path):
    pytest.importorskip("trimesh")
    with pytest.raises(ValueError, match="Supported mesh formats"):
        SimpleImporter({"colon": tmp_path / "mesh.usda"}).to_anatomy_collection()


# "renamed": save_mem=False with a MONAI that no longer has the private helper.
@pytest.mark.parametrize("save_mem", [True, False, "renamed"])
@pytest.mark.parametrize("demographics", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("data_dir_set", [True, False])
def test_paired_worker_keeps_complete_mask_and_matching_image(monkeypatch, tmp_path, capsys, fail, data_dir_set,
                                                              demographics, save_mem):
    root = tmp_path / "upstream"
    (root / "configs").mkdir(parents=True)
    # As upstream: dataset paths are relative to MONAI_DATA_DIRECTORY, not the checkout.
    (root / "configs/environment_rflow-ct.json").write_text(
        json.dumps({"all_anatomy_size_conditions_json": "datasets/all_anatomy_size_conditions.json"})
    )
    (root / "configs/config_infer.json").write_text(
        json.dumps({"anatomy_list": ["lung tumor"]})
    )
    data_dir = tmp_path / "monai_data"
    if data_dir_set:
        (data_dir / "datasets").mkdir(parents=True)
        (data_dir / "datasets/all_anatomy_size_conditions.json").write_text(json.dumps([{"organ_size": [0.5] * 10}]))
        monkeypatch.setenv("MONAI_DATA_DIRECTORY", str(data_dir))
    else:
        monkeypatch.delenv("MONAI_DATA_DIRECTORY", raising=False)
    downloads = []

    def download_model_data(version, root_dir, model_only=False):
        """Stub upstream download: provides the conditions file only under the data root."""
        downloads.append((version, root_dir, model_only))
        target = Path(root_dir) / "datasets/all_anatomy_size_conditions.json"
        if not model_only and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps([{"organ_size": [0.5] * 10}]))

    scripts = ModuleType("scripts")
    scripts.sample = ModuleType("scripts.sample")
    scripts.inference = ModuleType("scripts.inference")
    # Upstream's own torch; checkpoints as mask_generation_diffusion_unet_v2.pt stores them (float scale_factor).
    def original_load(path, **kwargs):
        return {"unet_state_dict": {}, "scale_factor": 0.75} if path == "v2.pt" else {"scale_factor": "tensor"}

    scripts.inference.torch = SimpleNamespace(load=original_load, tensor=lambda value: ("tensor", value))
    downloader = ModuleType("scripts.download_model_data")
    downloader.download_model_data = download_model_data
    monkeypatch.setitem(sys.modules, "scripts.download_model_data", downloader)
    def original_filter(labels, organs):
        return labels[:1]

    scripts.sample.filter_mask_with_organs = original_filter
    # MONAI's MAISI autoencoder releases the CUDA cache through this module function (NVBug 7201623).
    releases = []

    def original_empty_cache(save_mem):
        releases.append(save_mem)

    maisi = ModuleType("monai.apps.generation.maisi.networks.autoencoderkl_maisi")
    if save_mem != "renamed":
        maisi._empty_cuda_cache = original_empty_cache
    parent = None
    for name in ("monai", "monai.apps", "monai.apps.generation", "monai.apps.generation.maisi",
                 "monai.apps.generation.maisi.networks"):
        package = ModuleType(name)
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[1], package)
        monkeypatch.setitem(sys.modules, name, package)
        parent = package
    parent.autoencoderkl_maisi = maisi
    monkeypatch.setitem(sys.modules, maisi.__name__, maisi)

    def infer():
        environment = json.loads(Path(sys.argv[sys.argv.index("-e") + 1]).read_text())
        config = json.loads(Path(sys.argv[sys.argv.index("-i") + 1]).read_text())
        data_root = os.environ["MONAI_DATA_DIRECTORY"]  # Inference resolves the same root.
        # Demographic conditioning needs only weights: no 11.6 GB mask database download.
        assert downloads == [("rflow-ct", data_root, demographics)]
        assert environment["all_anatomy_size_conditions_json"] == os.path.join(
            data_root, "datasets/all_anatomy_size_conditions.json"
        )
        assert data_root == str(data_dir) if data_dir_set else data_root.startswith(str(tmp_path))
        assert config["num_output_samples"] == 1
        if demographics:
            assert config["controllable_anatomy_size"] == []
            assert config["controllable_demographics"] == [["age", 55.0], ["sex", "M"], ["bmi", 24.5]]
            assert config["spacing"] == [1.9, 1.9, 2.5] and config["anatomy_list"] == ["lung tumor"]
        else:
            assert config["controllable_anatomy_size"] == [["liver", 0.5]]
            assert "controllable_demographics" not in config and "spacing" not in config
        # nvbugs 6892486: upstream calls checkpoint["scale_factor"].to(device), so a float must arrive as a tensor.
        torch = scripts.inference.torch
        assert torch.load("v2.pt", map_location="cpu")["scale_factor"] == ("tensor", 0.75)
        assert torch.load("v1.pt")["scale_factor"] == "tensor"
        labels = np.array([1, 2, 62], dtype=np.uint8)
        np.testing.assert_array_equal(
            scripts.sample.filter_mask_with_organs(labels, [1]), labels
        )
        if save_mem != "renamed":
            maisi._empty_cuda_cache(True)  # As every MAISI split and norm layer does while decoding.
            assert releases == ([True] if save_mem is True else [])
        if fail:
            raise RuntimeError("generation failed")
        output = Path(environment["output_dir"])
        output.mkdir()
        nib.save(
            nib.Nifti1Image(np.ones((3, 4, 5), np.uint8), np.eye(4)),
            output / "sample_label.nii.gz",
        )
        nib.save(
            nib.Nifti1Image(np.full((3, 4, 5), 100, np.float32), np.eye(4)),
            output / "sample_image.nii.gz",
        )

    scripts.inference.main = infer
    monkeypatch.setitem(sys.modules, "scripts", scripts)
    mask, ct = tmp_path / "mask.nii.gz", tmp_path / "ct.nii.gz"
    options = {"demographics": [["age", 55.0], ["sex", "M"], ["bmi", 24.5]], "spacing": [1.9, 1.9, 2.5]} if demographics else {}
    if save_mem is not True:
        options["save_mem"] = False
    monkeypatch.setattr(sys, "argv", ["worker", "12", str(mask), str(ct)] + ([json.dumps(options)] if options else []))
    monkeypatch.chdir(root)
    original_argv = sys.argv
    # The separate-process path runs this exact source with `python -c`.
    code = inspect.getsource(module._generate) + "\nimport sys\n_generate(*sys.argv[1:])\n"
    if fail:
        with pytest.raises(RuntimeError, match="generation failed"):
            exec(compile(code, "<worker>", "exec"), {"__name__": "__main__"})
    else:
        exec(compile(code, "<worker>", "exec"), {"__name__": "__main__"})
    assert sys.argv is original_argv
    assert scripts.sample.filter_mask_with_organs is original_filter
    assert scripts.inference.torch.load is original_load
    if save_mem == "renamed":
        # Decodes as upstream does instead of failing on aarch64 only.
        assert not hasattr(maisi, "_empty_cuda_cache")
        assert "save_mem=False is ignored" in capsys.readouterr().err
    else:
        assert maisi._empty_cuda_cache is original_empty_cache
    assert os.environ.get("MONAI_DATA_DIRECTORY") == (str(data_dir) if data_dir_set else None)
    if fail:
        assert not mask.exists() and not ct.exists()
        return
    assert nib.load(mask).shape == nib.load(ct).shape == (3, 4, 5)
    assert np.all(nib.load(ct).get_fdata() == 100)


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("save_mem", [True, False])
def test_worker_reports_stage_times_and_decode_counters(monkeypatch, tmp_path, capsys, save_mem, fail, renamed):
    """NVBug 7201623: one run shows where NV-Generate's time and GPU memory work go, without changing it.

    ``renamed``: a MONAI without ``_empty_cuda_cache`` still releases, and the record says so.
    """
    import time

    root = tmp_path / "upstream"
    (root / "configs").mkdir(parents=True)
    (root / "configs/environment_rflow-ct.json").write_text(json.dumps({}))
    (root / "configs/config_infer.json").write_text(json.dumps({}))
    monkeypatch.setenv("MONAI_DATA_DIRECTORY", str(tmp_path / "data"))
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    clock = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])

    def wait(seconds):
        clock[0] += seconds

    # Upstream's torch: allocator counters move as the decodes allocate and release.
    stats = {"num_device_alloc": 0, "num_device_free": 0, "num_alloc_retries": 0, "reserved_bytes.all.peak": 0}
    cuda_calls = []

    def reset_peak_memory_stats():
        cuda_calls.append("reset")
        stats["reserved_bytes.all.peak"] = 0

    cuda = SimpleNamespace(is_initialized=lambda: True, memory_stats=lambda: dict(stats),
                           synchronize=lambda: cuda_calls.append("sync"), reset_peak_memory_stats=reset_peak_memory_stats)
    torch = SimpleNamespace(load=lambda *a, **k: {}, tensor=float, cuda=cuda, get_num_threads=lambda: 24)
    releases = []

    def empty_cuda_cache(save_mem):
        releases.append(save_mem)
        if save_mem:
            stats["num_device_free"] += 1

    maisi = ModuleType("monai.apps.generation.maisi.networks.autoencoderkl_maisi")
    if not renamed:
        maisi._empty_cuda_cache = empty_cuda_cache
    parent = None
    for name in ("monai", "monai.apps", "monai.apps.generation", "monai.apps.generation.maisi",
                 "monai.apps.generation.maisi.networks"):
        package = ModuleType(name)
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[1], package)
        monkeypatch.setitem(sys.modules, name, package)
        parent = package
    parent.autoencoderkl_maisi = maisi
    monkeypatch.setitem(sys.modules, maisi.__name__, maisi)

    class ReconModel:
        def __call__(self, z):
            return self.forward(z)

        def forward(self, z):  # One sliding window: two MAISI layers, each releasing the cache.
            wait(z)
            stats["num_device_alloc"] += 2
            stats["reserved_bytes.all.peak"] = max(stats["reserved_bytes.all.peak"], 2**30 * z)
            release = getattr(maisi, "_empty_cuda_cache", empty_cuda_cache)  # Renamed: released all the same.
            release(True)
            release(False)  # A layer built with save_mem=False never releases.
            release(True)
            return z

    def dynamic_infer(inferer, model, latents):
        return [model(latents) for _ in range(inferer)]

    forward = ReconModel.forward

    scripts = ModuleType("scripts")
    for name in ("sample", "sample_mask", "utils_infer", "inference"):
        setattr(scripts, name, ModuleType(f"scripts.{name}"))
        monkeypatch.setitem(sys.modules, f"scripts.{name}", getattr(scripts, name))
    inference = scripts.inference
    del scripts.inference

    def import_upstream(name):  # Importing upstream inference pulls in torch and MONAI: 1 s here.
        if name != "inference":
            raise AttributeError(name)
        wait(1)
        return inference

    scripts.__getattr__ = import_upstream
    scripts.utils_infer.ReconModel = ReconModel
    scripts.utils_infer.dynamic_infer = scripts.sample_mask.dynamic_infer = dynamic_infer
    downloader = ModuleType("scripts.download_model_data")
    downloader.download_model_data = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "scripts.download_model_data", downloader)
    scripts.sample.filter_mask_with_organs = lambda labels, organs: labels

    # As upstream: each generation step looks its decode up in its own module (sample_mask, utils_infer).
    def sample_one_mask():
        wait(3)  # Mask diffusion.
        scripts.sample_mask.dynamic_infer(8, ReconModel(), 1)  # 8 windows of 1 s.
        wait(1)  # softmax/argmax on the CPU.

    def sample_one_image():
        wait(4)  # Latent diffusion.
        scripts.utils_infer.dynamic_infer(8, ReconModel(), 0.5)
        if fail:
            raise RuntimeError("decode failed")
        wait(0.5)

    scripts.sample.ldm_conditional_sample_one_mask = sample_one_mask
    scripts.sample.ldm_conditional_sample_one_image = sample_one_image
    originals = {name: getattr(scripts.sample, name) for name in
                 ("ldm_conditional_sample_one_mask", "ldm_conditional_sample_one_image")}

    def infer():
        import os

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")
        wait(2)  # Loading the models.
        scripts.sample.ldm_conditional_sample_one_mask()
        scripts.sample.ldm_conditional_sample_one_image()
        wait(1.5)  # Quality check and saving.
        output = Path(json.loads(Path(sys.argv[sys.argv.index("-e") + 1]).read_text())["output_dir"])
        output.mkdir()
        nib.save(nib.Nifti1Image(np.ones((3, 4, 5), np.uint8), np.eye(4)), output / "sample_label.nii.gz")
        nib.save(nib.Nifti1Image(np.full((3, 4, 5), 100, np.float32), np.eye(4)), output / "sample_image.nii.gz")

    inference.main, inference.torch = infer, torch
    monkeypatch.setitem(sys.modules, "scripts", scripts)
    monkeypatch.chdir(root)
    mask, ct = tmp_path / "mask.nii.gz", tmp_path / "ct.nii.gz"
    options = {"demographics": [["age", 55.0]]} if save_mem else {"demographics": [["age", 55.0]], "save_mem": False}
    monkeypatch.setattr(sys, "argv", ["worker", "12", str(mask), str(ct), json.dumps(options)])
    code = inspect.getsource(module._generate) + "\nimport sys\n_generate(*sys.argv[1:])\n"
    if fail:
        with pytest.raises(RuntimeError, match="decode failed"):
            exec(compile(code, "<worker>", "exec"), {"__name__": "__main__"})
    else:
        exec(compile(code, "<worker>", "exec"), {"__name__": "__main__"})
    # Every hook is undone, and the decodes released the cache exactly as upstream would.
    assert {name: getattr(scripts.sample, name) for name in originals} == originals
    assert scripts.sample_mask.dynamic_infer is scripts.utils_infer.dynamic_infer is dynamic_infer
    assert ReconModel.forward is forward
    assert not hasattr(maisi, "_empty_cuda_cache") if renamed else maisi._empty_cuda_cache is empty_cuda_cache
    releasing = save_mem or renamed  # Without the MONAI function, save_mem=False is ignored.
    assert releases == ([True, False, True] * 16 if releasing else [])  # 16 windows ran, even when the CT failed.
    released = 16 if releasing else 0
    counted = "not counted" if renamed else released
    captured = capsys.readouterr()
    assert ("save_mem=False is ignored" in captured.err) is (renamed and not save_mem)
    # One line as each step ends, so a run that fails or is killed later still shows how far it got.
    assert f"[nvgenerate] mask_decode 8.0 s, 8 windows, cache releases {counted}\n" in captured.out
    assert "[nvgenerate] mask_generation 12.0 s\n" in captured.out
    assert f"[nvgenerate] ct_decode 4.0 s, 8 windows, cache releases {counted}\n" in captured.out
    assert f"[nvgenerate] image_generation {8.0 if fail else 8.5} s\n" in captured.out
    stats_file = tmp_path / "nvgenerate_stats.json"
    if fail:
        assert not stats_file.exists() and "stage times" not in captured.out
        return
    report = json.loads(stats_file.read_text())
    assert report["timings_s"] == {"import": 1.0, "prepare": 0.0, "setup": 2.0, "mask_diffusion": 3.0,
                                   "mask_decode": 8.0, "mask_postprocess": 1.0, "latent_generation": 4.0,
                                   "ct_decode": 4.0, "ct_postprocess": 0.5, "other": 1.5, "total": 25.0}
    releases_entry = None if renamed else released
    assert report["decodes"] == {
        "mask_decode": {"windows": 8, "cache_releases": releases_entry, "num_device_alloc": 16,
                        "num_device_free": released, "num_alloc_retries": 0, "peak_reserved_gib": 1.0},
        "ct_decode": {"windows": 8, "cache_releases": releases_entry, "num_device_alloc": 16,
                      "num_device_free": released, "num_alloc_retries": 0, "peak_reserved_gib": 0.5},
    }
    assert report["save_mem"] is releasing and report["torch_threads"] == 24 and report["peak_reserved_gib"] == 1.0
    assert report["pytorch_cuda_alloc_conf"] == "max_split_size_mb:128,expandable_segments:True"
    assert cuda_calls == ["sync", "reset", "sync"] * 2  # Each decode is timed between synchronizations.
    assert "[nvgenerate] stage times (s): import 1.0, prepare 0.0, setup 2.0, mask_diffusion 3.0" in captured.out
    assert f"[nvgenerate] mask_decode: 8 windows, cache releases {counted}, device alloc/free 16/{released}" in captured.out
    assert f"save_mem={releasing} PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True" in captured.out


def test_generation_keeps_the_workers_stage_stats(monkeypatch, tmp_path):
    """NVBug 7201623: the stage times written next to the mask reach NVGenerateImporter.generation_stats."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "scripts/inference.py").write_text("")
    (tmp_path / "configs/label_dict.json").write_text(json.dumps({"colon": 62}))
    runs = iter([{"timings_s": {"total": 52.0}}, None])

    def generate(seed, mask_output, ct_output, options):
        nib.save(nib.Nifti1Image(np.ones((3, 3, 3), np.uint8) * 62, np.eye(4)), mask_output)
        nib.save(nib.Nifti1Image(np.full((3, 3, 3), 100, np.float32), np.eye(4)), ct_output)
        stats = next(runs)
        if stats is not None:  # A worker that predates the stats file, or a mocked one, writes none.
            Path(mask_output).with_name("nvgenerate_stats.json").write_text(json.dumps(stats))

    monkeypatch.setattr(module, "_generate", generate)
    importer = NVGenerateImporter(source_root=tmp_path, seed=3)
    assert importer.generation_stats is None
    importer.to_anatomy_collection()
    assert importer.generation_stats == {"timings_s": {"total": 52.0}}
    importer.to_anatomy_collection()
    assert importer.generation_stats is None


@pytest.mark.parametrize("failure", ["grid", "meshing"])
def test_generation_stats_survive_a_failure_after_generation(monkeypatch, tmp_path, failure):
    """NVBug 7201623: stats are kept when the generated volumes fail the grid check or meshing."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "scripts/inference.py").write_text("")
    (tmp_path / "configs/label_dict.json").write_text(json.dumps({"colon": 62}))
    stats = {"timings_s": {"mask_decode": 13.0, "total": 52.0}}

    def generate(seed, mask_output, ct_output, options):
        nib.save(nib.Nifti1Image(np.ones((3, 3, 3), np.uint8) * 62, np.eye(4)), mask_output)
        shape = (4, 3, 3) if failure == "grid" else (3, 3, 3)
        nib.save(nib.Nifti1Image(np.full(shape, 100, np.float32), np.eye(4)), ct_output)
        Path(mask_output).with_name("nvgenerate_stats.json").write_text(json.dumps(stats))

    def failing_meshing(*args, **kwargs):
        raise RuntimeError("meshing failed")

    monkeypatch.setattr(module, "_generate", generate)
    if failure == "meshing":
        monkeypatch.setattr(module, "segmentation_anatomy", failing_meshing)
    importer = NVGenerateImporter(source_root=tmp_path, seed=3)
    with pytest.raises((ValueError, RuntimeError), match="physical grid" if failure == "grid" else "meshing failed"):
        importer.to_anatomy_collection()
    assert importer.generation_stats == stats
    assert importer.ct_scan is None and importer.label_image is None
