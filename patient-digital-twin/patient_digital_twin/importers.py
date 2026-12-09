# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Importers: turn segmentations, model output, or mesh files into an ``AnatomyCollection``.

Every importer is constructed with its inputs and returns anatomy from
``to_anatomy_collection()``; wrap the result in ``HumanBody``.

- ``SegmentationImporter``: an existing labeled NIfTI + label dictionary, a directory
  of binary NIfTI masks (one file per structure), or a ZYX NumPy label array. Meshes
  each present label (marching cubes + the image's full affine), centers it in a local
  frame, and records the source label volume and registration on the collection.
- ``NVSegmentImporter``: runs the NV-Segment-CTMR MONAI bundle on a CT/MR NIfTI and
  meshes the requested catalog labels from its output.
- ``NVGenerateImporter``: runs NV-Generate-CTMR (tested at ``NV_GENERATE_COMMIT``) to
  synthesize a paired CT and label volume, optionally conditioned on patient
  ``demographics`` (age, sex, BMI or weight); meshes the labels and keeps the CT on
  ``ct_scan`` for ``HumanBody.attach_scan``.
- ``SimpleImporter``: named STL/OBJ meshes (XYZ meters) with optional rigid placements.
- ``segmentation_anatomy``: mesh a backend label NIfTI against the catalog (used by the
  NV importers, and by tests that mock inference).

Model backends are optional and imported only when inference runs. Upstream code uses
paths relative to its checkout, so in-process inference temporarily changes the working
directory under a lock; pass ``python_executable`` to run it in a separate process.
"""

from __future__ import annotations

import importlib
import inspect
import json
import numbers
import os
import re
import secrets
import subprocess
import sys
import warnings
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any, cast

import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage
from numpy.typing import ArrayLike, NDArray

from .anatomy import CATALOG, AnatomyCollection, canonical_name
from .geometry import (
    mask_to_mesh,
    rigid_transform,
    transform_points,
    validate_triangles,
)
from .scan_volume import ScanVolume

SKIP = re.compile(r"^(background|body|dummy\d*|.*_trunc)$")
_UNITS = {"unknown": 0.001, "mm": 0.001, "meter": 1.0, "micron": 1e-6}
#: NV-Generate-CTMR commit that ``NVGenerateImporter`` is tested with (upstream main, 2026-10-20).
NV_GENERATE_COMMIT = "f6362e4d0bc572e387f35b522369f0f15b27dade"
#: Patient characteristics NV-Generate-CTMR's mask diffusion model is conditioned on (upstream units).
DEMOGRAPHICS = ("age", "sex", "weight", "bmi")


def _load_nifti(path: str | Path) -> SpatialImage:
    """``nib.load`` typed as the spatial image every caller expects."""
    return cast(SpatialImage, nib.load(str(path)))


def nifti_affine_m(image: SpatialImage) -> NDArray[np.float64]:
    """Return a 3D NIfTI's XYZ-voxel-to-world 4x4 affine in meters (missing units mean mm).

    Example:
        ``nifti_affine_m(nib.load("labels.nii.gz"))``
    """
    header: Any = image.header  # NIfTI headers carry spatial units; the stub type does not.
    unit = header.get_xyzt_units()[0]
    if len(image.shape) != 3 or unit not in _UNITS:
        raise ValueError(f"Expected a 3D NIfTI in supported units, got {image.shape} in {unit}")
    affine = image.affine.copy()
    affine[:3] *= _UNITS[unit]
    return affine


def _labelmap(value: Mapping[Any, Any] | str | Path) -> dict[int, str]:
    """Normalize an ID->name or NV-Generate name->ID mapping (or a JSON file of either) to ID->name."""
    mapping: Mapping[Any, Any] = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    try:
        items = [(int(k), v) if isinstance(v, str) else (int(v), k) for k, v in dict(mapping).items()]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid labelmap: {exc}") from exc
    result = dict(items)
    if not result or len(result) != len(items) or min(result) < 0 or not all(
        isinstance(name, str) and name.strip() for name in result.values()
    ):
        raise ValueError("labelmap must be a non-empty, unique ID<->name mapping")
    return result


Region = tuple[NDArray[np.intp], NDArray[np.bool_]]


def _crop(mask: NDArray[np.bool_]) -> Region | None:
    """``(low_zyx, cropped mask)`` for a binary ZYX mask, or None when it is empty."""
    from scipy.ndimage import find_objects

    box = find_objects(mask.astype(np.uint8))
    if not box or box[0] is None:
        return None
    low = np.array([s.start for s in box[0]])
    return low, mask[box[0]].copy()


def _union(first: Region | None, second: Region | None) -> Region | None:
    """Union two cropped masks on the same grid (for files that share a canonical name)."""
    if first is None or second is None:
        return first or second
    low = np.minimum(first[0], second[0])
    high = np.maximum(first[0] + first[1].shape, second[0] + second[1].shape)
    window = np.zeros(high - low, bool)
    for start, mask in (first, second):
        offset = start - low
        window[tuple(slice(o, o + n) for o, n in zip(offset, mask.shape))] |= mask
    return low, window


def _load_masks(
    path: Path, names: Iterable[str] | None
) -> tuple[tuple[int, int, int], dict[str, Region | None], NDArray[np.float64]]:
    """Read a directory of binary NIfTI masks (named by file) as independent cropped masks.

    Masks may overlap: each structure keeps its own voxels. Returns ``(grid shape ZYX,
    {canonical name: (low_zyx, cropped mask) or None when empty}, voxel-to-meter affine)``.
    """
    files = {f.name.removesuffix(".gz").removesuffix(".nii"): f
             for f in sorted(path.glob("*.nii")) + sorted(path.glob("*.nii.gz"))}
    files = {n: f for n, f in files.items() if not SKIP.fullmatch(canonical_name(n))}
    if names is not None:
        selected = {canonical_name(n) for n in names}
        if missing := selected - {canonical_name(n) for n in files}:
            raise ValueError(f"Missing binary masks: {sorted(missing)}")
        files = {n: f for n, f in files.items() if canonical_name(n) in selected}
    if not files:
        raise FileNotFoundError(f"No NIfTI masks in {path}")
    reference = _load_nifti(next(iter(files.values())))
    shape, affine = reference.shape[::-1], nifti_affine_m(reference)
    regions: dict[str, Region | None] = {}
    for name, file in files.items():
        image = _load_nifti(file)
        data = np.asanyarray(image.dataobj)
        if image.shape != shape[::-1] or not np.allclose(nifti_affine_m(image), affine, atol=1e-8):
            raise ValueError(f"Mask grid/affine mismatch: {file}")
        if not np.isin(data, [0, 1]).all():
            raise ValueError(f"Expected a binary mask: {file}")
        key = canonical_name(name)
        region = _crop(data.transpose(2, 1, 0).astype(bool))
        regions[key] = _union(regions[key], region) if key in regions else region
    return (int(shape[0]), int(shape[1]), int(shape[2])), regions, affine


class SegmentationImporter:
    """Mesh an existing segmentation: a labeled NIfTI, a binary-mask directory, or a label array.

    Construction reads and validates the labels into ``masks``: one cropped boolean mask per
    canonical structure name (``(low_zyx, mask)``, or None when empty) on the shared
    ``shape_zyx`` grid. Directory masks may overlap; each structure keeps its own voxels.
    ``to_anatomy_collection()`` meshes every mask independently.

    Examples:
        ``SegmentationImporter("labels.nii.gz", "label_dict.json")`` (NV-Generate name->ID JSON),
        ``SegmentationImporter("labels.nii.gz", {1: "liver", 5: "aorta"})``,
        ``SegmentationImporter("masks/", names=["aorta"])`` (one ``<name>.nii.gz`` per structure),
        ``SegmentationImporter(labels_zyx, {1: "liver"}, affine_xyz_to_imaging_m=affine)``.
    """

    def __init__(
        self,
        source: str | Path | ArrayLike,
        labelmap: Mapping[Any, Any] | str | Path | None = None,
        *,
        names: Iterable[str] | None = None,
        affine_xyz_to_imaging_m: ArrayLike | None = None,
    ) -> None:
        """Read labels from ``source``.

        Args:
            source: Labeled NIfTI path, binary-mask directory, or ZYX integer array.
            labelmap: ID->name or name->ID mapping or JSON path; required unless ``source``
                is a directory (whose filenames are the names).
            names: Directory only: load just these structures.
            affine_xyz_to_imaging_m: Array only: XYZ voxel index to meters (default 1 mm voxels).
        """
        if isinstance(source, (str, Path)) and Path(source).is_dir():
            self.shape_zyx, self.masks, affine = _load_masks(Path(source), names)
            self.affine_xyz_to_imaging_m = affine.copy()
            return
        if names is not None:
            raise ValueError("names selects files in a binary-mask directory only")
        if labelmap is None:
            raise ValueError("Pass the matching label dictionary (e.g. configs/label_dict.json)")
        labels, source_affine = _labelmap(labelmap), affine_xyz_to_imaging_m
        source_volume: ArrayLike
        if isinstance(source, (str, Path)):
            image = _load_nifti(source)
            source_volume, source_affine = np.asanyarray(image.dataobj).transpose(2, 1, 0), nifti_affine_m(image)
        else:
            source_volume = source
        volume = np.asarray(source_volume)
        affine = np.diag([0.001] * 3 + [1.0]) if source_affine is None else np.asarray(source_affine, dtype=float)
        if (volume.ndim != 3 or min(volume.shape) == 0 or not np.isfinite(volume).all()
                or np.any(volume < 0) or np.any(volume != np.floor(volume))
                or np.any(volume > np.iinfo(np.int32).max)):
            raise ValueError("Expected a finite non-negative 3D integer segmentation")
        if (affine.shape != (4, 4) or not np.isfinite(affine).all()
                or not np.allclose(affine[3], [0, 0, 0, 1]) or abs(np.linalg.det(affine[:3, :3])) < 1e-18):
            raise ValueError("Expected an invertible finite voxel-to-imaging affine")
        if missing := set(map(int, np.unique(volume))) - {0} - labels.keys():
            raise ValueError(f"Present IDs missing from labelmap: {sorted(missing)}")
        self.affine_xyz_to_imaging_m = affine.copy()
        self.shape_zyx = (int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2]))
        self.masks = self._label_regions(volume.astype(np.int32), labels)

    @staticmethod
    def _label_regions(volume: NDArray[np.int32], labels: Mapping[int, str]) -> dict[str, Region | None]:
        """Split a label volume into one cropped mask per canonical name (IDs sharing a name merge)."""
        from scipy.ndimage import find_objects

        boxes = find_objects(volume)
        ids_by_name: dict[str, list[int]] = {}
        for label_id, raw in labels.items():
            name = canonical_name(raw)
            if label_id and not SKIP.fullmatch(name):
                ids_by_name.setdefault(name, []).append(label_id)
        regions: dict[str, Region | None] = {}
        for name, ids in ids_by_name.items():
            present = [i for i in ids if i <= len(boxes) and boxes[i - 1] is not None]
            if not present:
                regions[name] = None
                continue
            low = np.min([[b.start for b in boxes[i - 1]] for i in present], axis=0)
            high = np.max([[b.stop for b in boxes[i - 1]] for i in present], axis=0)
            regions[name] = low, np.isin(volume[tuple(slice(a, b) for a, b in zip(low, high))], present)
        return regions

    def to_anatomy_collection(self, *, strict: bool = False) -> AnatomyCollection:
        """Mesh every present label into a structure; labels with no voxels stay empty.

        Each mesh is centered in its own local frame (XYZ meters) with a rigid
        ``local_to_body``; the body origin is the anatomy's bounding-box center, and
        ``body_to_imaging`` maps it back to the image's RAS meters. With ``strict=True``
        label names missing from the catalog raise ``ValueError``.
        """
        body = AnatomyCollection.from_names(self.masks, strict=strict)
        bounds: list[NDArray[np.floating]] = []
        flip = np.linalg.det(self.affine_xyz_to_imaging_m[:3, :3]) < 0
        for name, region in self.masks.items():
            if region is None:
                continue
            low, window = region
            vertices, faces = mask_to_mesh(window)  # Voxel XYZ; the full affine follows.
            vertices = transform_points(vertices + low[::-1], self.affine_xyz_to_imaging_m)
            structure, center = body.structures[name], vertices.mean(0)
            # A reflected affine must reverse winding to keep normals outward.
            structure.vertices, structure.faces = vertices - center, faces[:, ::-1].copy() if flip else faces
            structure.local_to_body[:3, 3] = center
            bounds += [vertices.min(0), vertices.max(0)]
        registration = np.eye(4)
        registration[:3, 3] = (np.min(bounds, 0) + np.max(bounds, 0)) / 2 if bounds else 0
        body.body_to_imaging = registration
        for structure in body.structures.values():
            if structure.mesh.vertices is not None:
                structure.local_to_body[:3, 3] -= registration[:3, 3]
                structure.local_to_world = structure.local_to_body.copy()
        return body


def _supported(labelmap: Mapping[Any, str], names: Iterable[str] | None = None) -> dict[int, str]:
    """Backend label IDs whose names are in the catalog (and in names, when given)."""
    labels = {int(i): canonical_name(n) for i, n in labelmap.items()}
    labels = {i: n for i, n in labels.items() if n in CATALOG}
    wanted = None if names is None else {canonical_name(n) for n in names}
    if wanted is not None and (not wanted or wanted - set(labels.values())):
        raise ValueError(f"Unsupported anatomical classes: {sorted(wanted - set(labels.values())) or 'none'}")
    return {i: n for i, n in labels.items() if wanted is None or n in wanted}


def segmentation_anatomy(
    image: SpatialImage, labelmap: Mapping[Any, str], *, names: Iterable[str] | None = None
) -> AnatomyCollection:
    """Mesh a backend's label NIfTI, keeping only catalog labels (and only ``names``, if given).

    Example:
        ``segmentation_anatomy(nib.load("seg.nii.gz"), {6: "aorta"}, names=["aorta"])``
    """
    labels = _supported(labelmap, names)
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3 or not np.isfinite(data).all() or np.any(data != np.floor(data)):
        raise ValueError("Backend output must be a finite integer-valued 3D segmentation")
    data = np.where(np.isin(data, list(labels)), data, 0).transpose(2, 1, 0)
    importer = SegmentationImporter(data, labels, affine_xyz_to_imaging_m=nifti_affine_m(image))
    return importer.to_anatomy_collection()


_BACKEND_LOCK = RLock()


@contextmanager
def _backend(root: Path) -> Iterator[None]:
    """Serialize in-process inference; upstream needs its checkout as cwd and `scripts` package."""
    def scripts() -> list[str]:
        """Names of loaded modules in the upstream top-level ``scripts`` package."""
        return [n for n in sys.modules if n == "scripts" or n.startswith("scripts.")]

    with _BACKEND_LOCK:
        cwd, path, argv = Path.cwd(), sys.path[:], sys.argv
        saved = {name: sys.modules.pop(name) for name in scripts()}
        try:
            sys.path.insert(0, str(root))
            os.chdir(root)
            importlib.invalidate_caches()
            yield
        finally:
            for name in scripts():
                del sys.modules[name]
            sys.modules.update(saved)
            sys.path[:], sys.argv = path, argv
            os.chdir(cwd)
            importlib.invalidate_caches()


class NVSegmentImporter:
    """Segment a CT or MR NIfTI with the NV-Segment-CTMR MONAI bundle, then mesh the result.

    Install ``patient-digital-twin[nvsegment]`` and clone the upstream bundle with weights.

    Example:
        ``NVSegmentImporter("ct.nii.gz", bundle_root="NV-Segment-CTMR/NV-Segment-CTMR")``
        ``.to_anatomy_collection(names=["aorta"])``
    """

    def __init__(
        self,
        image: str | Path | SpatialImage,
        *,
        bundle_root: str | Path | None = None,
        modality: str = "CT",
        python_executable: str | Path | None = None,
    ) -> None:
        """Prepare the input image (stored as a millimeter NIfTI on ``self.image``).

        Args:
            image: 3D NIfTI path or loaded image.
            bundle_root: Inner NV-Segment-CTMR bundle directory (default ``$NV_SEGMENT_CTMR_ROOT``).
            modality: ``"CT"`` or ``"MR"``.
            python_executable: Run inference in this interpreter instead of in-process.
        """
        loaded = _load_nifti(image) if isinstance(image, (str, Path)) else image
        data = np.asanyarray(loaded.dataobj)
        if data.ndim != 3 or not np.isfinite(data).all():
            raise ValueError("Input image must be a finite 3D volume")
        affine = nifti_affine_m(loaded)
        affine[:3] *= 1000  # Backends assume NIfTI millimeters regardless of header units.
        self.image = nib.Nifti1Image(data.astype(np.float32), affine)
        self.image.header.set_xyzt_units("mm")
        self.root = Path(bundle_root or os.environ.get("NV_SEGMENT_CTMR_ROOT", ".")).resolve()
        self.modality, self.python_executable = modality.upper(), python_executable
        if self.modality not in ("CT", "MR"):
            raise ValueError("modality must be CT or MR")

    def to_anatomy_collection(self, *, names: Iterable[str] | None = None) -> AnatomyCollection:
        """Run inference for ``names`` (default: every supported catalog label) and mesh the output.

        Raises ``ImportError`` if the bundle is missing and ``ValueError`` for unsupported names.
        """
        config, meta = self.root / "configs/inference.json", self.root / "configs/metadata.json"
        if not config.is_file():
            raise ImportError("NV-Segment-CTMR bundle is missing: clone https://github.com/NVIDIA-Medtech/"
                              "NV-Segment-CTMR and set bundle_root to its inner NV-Segment-CTMR directory.")
        dataset = "CT" if self.modality == "CT" else "MRI"
        definitions = json.loads((self.root / "configs/label_dict.json").read_text())
        supported = _supported({v["index"]: k for k, v in definitions.items() if dataset in v.get("datasets", [])}, names)
        if not supported:
            raise ValueError(f"No catalog labels supported by NV-Segment for {self.modality}")
        with TemporaryDirectory(prefix="patient-nvsegment-") as temp_dir:
            temp = Path(temp_dir)
            nib.save(self.image, temp / "image.nii.gz")
            overrides = json.loads(config.read_text())
            overrides.update(
                bundle_root=str(self.root), input_dict={"image": str(temp / "image.nii.gz")},
                modality=f"{dataset}_BODY", everything_labels=list(supported),
                output_dir=str(temp / "masks"), output_postfix="segmentation", separate_folder=False,
            )
            (temp / "inference.json").write_text(json.dumps(overrides))
            if self.python_executable is None:
                with _backend(self.root):
                    from monai.bundle import run

                    run(config_file=str(temp / "inference.json"), meta_file=str(meta))
            else:
                subprocess.run([str(self.python_executable), "-m", "monai.bundle", "run", "--config_file",
                                str(temp / "inference.json"), "--meta_file", str(meta)], cwd=self.root, check=True)
            outputs = list((temp / "masks").rglob("*.nii.gz"))
            if len(outputs) != 1:
                raise RuntimeError(f"Expected one NV-Segment output, found {len(outputs)}")
            result = _load_nifti(outputs[0])
            if result.shape != self.image.shape or not np.allclose(
                nifti_affine_m(result), nifti_affine_m(self.image), atol=1e-6
            ):
                raise ValueError("NV-Segment output must match the input image physical grid")
            return segmentation_anatomy(result, supported, names=names)


def _generate(seed: "int | str", mask_output: "str | Path", ct_output: "str | Path", options: str = "{}") -> None:
    """Run upstream NV-Generate rflow-ct inference from its checkout; self-contained for -c.

    Data files resolve exactly as upstream does: ``datasets/...`` entries live under
    ``$MONAI_DATA_DIRECTORY`` (or a fresh directory when it is unset), downloaded by
    upstream's ``download_model_data``. Inference then runs against that same root.

    ``options`` is a JSON object. ``demographics`` (upstream ``[[name, value], ...]`` pairs)
    conditions the mask diffusion on patient characteristics instead of the reference
    liver size, and needs only the model weights. ``spacing`` (mm) and ``output_size``
    (voxels) replace upstream's default output grid. ``"save_mem": false`` stops MONAI's
    MAISI autoencoders (mask and CT decode) from emptying the CUDA cache after every split
    and norm layer (``NVGenerateImporter.save_mem``); the computation is unchanged.

    It prints a ``[nvgenerate]`` line as each generation step and decode ends, so a failed or
    killed run still shows how far it got. After a successful run it prints per-stage times
    (importing upstream, preparing data and configs, model setup, mask diffusion, mask decode,
    mask post-processing, latent generation, CT decode, CT post-processing) and, for each
    decode, its window count, MAISI cache releases, ``torch.cuda.memory_stats`` allocation
    counters and peak reserved memory, then writes them to ``nvgenerate_stats.json`` next to
    ``mask_output`` (NVBug 7201623). These hooks only measure; the generation is unchanged.
    Outside the times: the interpreter start of a ``-c`` worker, and writing
    ``nvgenerate_stats.json`` and copying the two NIfTIs out of ``generated/`` at the end.
    """
    import time

    entered = time.perf_counter()  # Before the upstream imports, which pull in torch and MONAI.
    import importlib
    import json
    import os
    import shutil
    import sys
    import tempfile
    from pathlib import Path

    from scripts import inference, sample
    from scripts.download_model_data import download_model_data

    imported = time.perf_counter()

    settings = json.loads(options)
    demographics = settings.get("demographics")
    folder = Path(mask_output).parent
    data_root = os.environ.get("MONAI_DATA_DIRECTORY") or tempfile.mkdtemp(prefix="data-", dir=folder)
    os.makedirs(data_root, exist_ok=True)
    # Skips files that already exist. Demographic conditioning reads no datasets/ files.
    download_model_data("rflow-ct", data_root, model_only=bool(demographics))
    environment = json.loads(Path("configs/environment_rflow-ct.json").read_text())
    # Upstream's rule; absolute paths survive its own os.path.join(root_dir, value) unchanged.
    environment = {k: os.path.join(data_root, v) if "datasets/" in v else v for k, v in environment.items()}
    config = json.loads(Path("configs/config_infer.json").read_text())
    config.update(num_output_samples=1, image_output_ext=".nii.gz", label_output_ext=".nii.gz")
    # Either condition triggers fresh mask diffusion instead of selecting a cached mask.
    if demographics:
        config.update(controllable_anatomy_size=[], controllable_demographics=demographics)
    else:
        conditions = json.loads(Path(environment["all_anatomy_size_conditions_json"]).read_text())
        config.update(controllable_anatomy_size=[["liver", conditions[0]["organ_size"][1]]])
    config.update({key: settings[key] for key in ("spacing", "output_size") if key in settings})
    environment["output_dir"] = str(folder / "generated")
    (folder / "environment.json").write_text(json.dumps(environment))
    (folder / "inference.json").write_text(json.dumps(config))
    release_cache = settings.get("save_mem", True) is not False
    try:
        from monai.apps.generation.maisi.networks import autoencoderkl_maisi
    except ImportError:
        if not release_cache:
            raise
        autoencoderkl_maisi = None
    # MAISI blocks release the cache through this module function, so replacing it covers them all (see the
    # hooks below). It is private to MONAI: if a release renames it, decode as upstream does rather than fail,
    # and record the releases as not counted.
    counting_releases = getattr(autoencoderkl_maisi, "_empty_cuda_cache", None) is not None
    if not release_cache and not counting_releases:
        release_cache = True
        print("warning: this MONAI has no autoencoderkl_maisi._empty_cuda_cache; save_mem=False is ignored "
              "and the decodes empty the CUDA cache as upstream does", file=sys.stderr)
    # Upstream keeps only the conditioning organ in its saved mask; keep every label.
    original_filter, original_argv = sample.filter_mask_with_organs, sys.argv
    original_root = os.environ.get("MONAI_DATA_DIRECTORY")
    original_load = inference.torch.load
    sample.filter_mask_with_organs = lambda labels, organs: labels

    def load_with_tensor_scale_factor(*args, **kwargs):
        # mask_generation_diffusion_unet_v2.pt stores scale_factor as a float, but upstream inference calls
        # .to(device) on it (NV-Generate-CTMR 5cb04e8 onwards); a 0-d tensor works for both.
        checkpoint = original_load(*args, **kwargs)
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("scale_factor"), (int, float)):
            checkpoint["scale_factor"] = inference.torch.tensor(float(checkpoint["scale_factor"]))
        return checkpoint

    inference.torch.load = load_with_tensor_scale_factor

    # NVBug 7201623: time every stage and count the GPU memory work of both decodes, so one run on a
    # slow host shows where the time goes. Diagnostic only: each hook calls the upstream function as is.
    cuda = getattr(inference.torch, "cuda", None)
    counts = {"windows": 0, "cache_releases": 0}
    spans, hooks, peak = [], [], [0]
    decodes: dict = {}  # Local annotations are not evaluated, so the -c worker needs no typing import.
    counters = ("num_device_alloc", "num_device_free", "num_alloc_retries")

    def cuda_stats(call=None):
        """torch.cuda.memory_stats() once upstream has started CUDA (after ``call``), else {}."""
        try:
            if not cuda.is_initialized():
                return {}
            if call:
                getattr(cuda, call)()
            stats = cuda.memory_stats()
        except Exception:  # noqa: BLE001 - diagnostics never stop a generation.
            return {}
        peak[0] = max(peak[0], stats.get("reserved_bytes.all.peak", 0))
        return stats

    def hook(owner, name, wrap):
        original = getattr(owner, name, None)
        if original is not None:
            hooks.append((owner, name, original))
            setattr(owner, name, wrap(original))

    def timed(stage, decode=False):
        def wrap(function):
            def timed_call(*args, **kwargs):
                if decode:  # Synchronize so queued diffusion kernels are not counted as decode time.
                    before, counted = cuda_stats("synchronize"), dict(counts)
                    cuda_stats("reset_peak_memory_stats")
                start = time.perf_counter()
                try:
                    return function(*args, **kwargs)
                finally:
                    after = cuda_stats("synchronize") if decode else {}
                    spans.append((stage, start, time.perf_counter()))
                    if decode:
                        entry = decodes.setdefault(stage, dict.fromkeys(("windows", "cache_releases", *counters), 0))
                        for key in counts:
                            entry[key] += counts[key] - counted[key]
                        for key in counters:
                            entry[key] += after.get(key, 0) - before.get(key, 0)
                        entry["peak_reserved_gib"] = round(max(entry.get("peak_reserved_gib", 0),
                                                               after.get("reserved_bytes.all.peak", 0) / 2**30), 2)
                        if not counting_releases:
                            entry["cache_releases"] = None  # Not hooked, so not counted.
                    # Printed as each step ends, so a run that fails or is killed later still shows it.
                    print(f"[nvgenerate] {stage} {spans[-1][2] - start:.1f} s"
                          + (f", {describe(decodes[stage])}" if decode else ""), flush=True)
            return timed_call
        return wrap

    def describe(entry):
        releases = "not counted" if entry["cache_releases"] is None else entry["cache_releases"]
        return f"{entry['windows']} windows, cache releases {releases}"

    def count_windows(forward):
        def counted_forward(*args, **kwargs):
            counts["windows"] += 1
            return forward(*args, **kwargs)
        return counted_forward

    def count_releases(release):
        def maisi_release(save_mem):  # MAISI passes its layer's save_mem; save_mem=False skips every release.
            if release_cache:
                counts["cache_releases"] += bool(save_mem)
                release(save_mem)
        return maisi_release

    def upstream(name):
        try:
            return importlib.import_module(f"scripts.{name}")
        except ImportError:
            return None

    sys.argv = ["inference", "-t", "configs/config_network_rflow.json", "-e", str(folder / "environment.json"),
                "-i", str(folder / "inference.json"), "--random-seed", str(seed), "--version", "rflow-ct"]
    os.environ["MONAI_DATA_DIRECTORY"] = data_root  # Inference resolves (and downloads into) the same root.
    try:
        sample_mask, utils_infer = upstream("sample_mask"), upstream("utils_infer")
        hook(sample, "ldm_conditional_sample_one_mask", timed("mask_generation"))
        hook(sample, "ldm_conditional_sample_one_image", timed("image_generation"))
        hook(sample_mask, "dynamic_infer", timed("mask_decode", decode=True))
        hook(utils_infer, "dynamic_infer", timed("ct_decode", decode=True))
        hook(getattr(utils_infer, "ReconModel", None), "forward", count_windows)  # One call per decode window.
        hook(autoencoderkl_maisi, "_empty_cuda_cache", count_releases)
        started = time.perf_counter()
        inference.main()
    finally:
        finished = time.perf_counter()
        sample.filter_mask_with_organs, sys.argv = original_filter, original_argv
        inference.torch.load = original_load
        for owner, name, original in reversed(hooks):
            setattr(owner, name, original)
        if original_root is None:
            os.environ.pop("MONAI_DATA_DIRECTORY", None)
        else:
            os.environ["MONAI_DATA_DIRECTORY"] = original_root
    # Each generation step splits at its decode: diffusion before, post-processing after.
    phases = {"mask_generation": ("mask_diffusion", "mask_decode", "mask_postprocess"),
              "image_generation": ("latent_generation", "ct_decode", "ct_postprocess")}
    timings = {"import": imported - entered, "prepare": started - imported,  # Data check, configs and hooks.
               "setup": (min(span[1] for span in spans) if spans else finished) - started}
    for stage, start, end in spans:
        if stage in phases:
            first, decode, last = phases[stage]
            inner = [span for span in spans if span[0] == decode and start <= span[1] and span[2] <= end]
            timings[first] = timings.get(first, 0) + (inner[0][1] if inner else end) - start
            timings[last] = timings.get(last, 0) + end - (inner[-1][2] if inner else end)
        else:
            timings[stage] = timings.get(stage, 0) + end - start
    timings = {key: timings[key] for key in ("import", "prepare", "setup", *phases["mask_generation"],
                                             *phases["image_generation"]) if key in timings}
    timings["other"] = finished - entered - sum(timings.values())  # Quality check and writing the NIfTIs.
    timings["total"] = finished - entered
    stats = {"timings_s": {key: round(value, 2) for key, value in timings.items()}, "decodes": decodes,
             "save_mem": release_cache, "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
             "peak_reserved_gib": round(max([peak[0] / 2**30] + [d["peak_reserved_gib"] for d in decodes.values()]), 2)}
    try:
        stats["torch_threads"] = inference.torch.get_num_threads()
    except Exception:  # noqa: BLE001
        stats["torch_threads"] = None
    print("[nvgenerate] stage times (s): " + ", ".join(f"{k} {v}" for k, v in stats["timings_s"].items()), flush=True)
    for stage, entry in decodes.items():
        print(f"[nvgenerate] {stage}: {describe(entry)}, device alloc/free {entry['num_device_alloc']}/"
              f"{entry['num_device_free']}, alloc retries {entry['num_alloc_retries']}, peak reserved "
              f"{entry['peak_reserved_gib']} GiB", flush=True)
    print(f"[nvgenerate] save_mem={release_cache} PYTORCH_CUDA_ALLOC_CONF={stats['pytorch_cuda_alloc_conf']} "
          f"torch threads {stats['torch_threads']}", flush=True)
    # NVGenerateImporter reads this file back (generation_stats).
    Path(mask_output).with_name("nvgenerate_stats.json").write_text(json.dumps(stats))
    images = list((folder / "generated").glob("*_image.nii.gz"))
    if len(images) != 1:
        raise RuntimeError(f"Expected one generated CT, found {len(images)}")
    mask = images[0].with_name(images[0].name.replace("_image.nii.gz", "_label.nii.gz"))
    if not mask.is_file():
        raise RuntimeError("Generated CT is missing its paired segmentation")
    shutil.copyfile(mask, mask_output)
    shutil.copyfile(images[0], ct_output)


def _demographics(values: Mapping[str, Any]) -> list[list[Any]]:
    """Validate patient characteristics into upstream ``controllable_demographics`` pairs.

    Accepts ``age`` (years), ``sex`` (``"M"``/``"F"``), and ``bmi`` (kg/m²) or ``weight``
    (kg), not both: upstream recorded BMI and weight for nearly disjoint training cases and
    never trained height. Upstream itself warns outside its training ranges (age 19-87, BMI 18-63,
    weight 22-144 kg).

    Example:
        ``_demographics({"age": 55, "sex": "m", "bmi": 24.5}) == [["age", 55.0], ["sex", "M"], ["bmi", 24.5]]``
    """
    values = dict(values)
    if "height" in values:
        raise ValueError("NV-Generate-CTMR is not trained on height; pass bmi or weight instead")
    if unknown := set(values) - set(DEMOGRAPHICS):
        raise ValueError(f"Unsupported demographics {sorted(unknown)}; choose from {list(DEMOGRAPHICS)}")
    if not values or {"bmi", "weight"} <= values.keys():
        raise ValueError("Provide at least one demographic, and bmi or weight but not both")
    pairs: list[list[Any]] = []
    for name in DEMOGRAPHICS:
        if name not in values:
            continue
        value = values[name]
        if name == "sex":
            if str(value).upper() not in ("M", "F"):
                raise ValueError(f"sex must be 'M' or 'F', got {value!r}")
            pairs.append([name, str(value).upper()])
        elif isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0 < float(value) < np.inf:
            raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        else:
            pairs.append([name, float(value)])
    return pairs


def _checkout_commit(root: Path) -> str | None:
    """The git HEAD commit of an upstream checkout, or None when it is not a readable git checkout."""
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


class NVGenerateImporter:
    """Generate a synthetic patient (paired CT + labels) with NV-Generate-CTMR, then mesh it.

    Install ``patient-digital-twin[nvgenerate]`` and check out upstream at ``NV_GENERATE_COMMIT``
    with its weights. After import, ``ct_scan`` holds the generated CT, ``label_image`` the
    paired label NIfTI (upstream ``configs/label_dict.json`` IDs), and ``seed`` the seed used.

    Example:
        ``generator = NVGenerateImporter(source_root="NV-Generate-CTMR", demographics={"sex": "F", "bmi": 31})``
        ``body = HumanBody(generator.to_anatomy_collection(names=["aorta"]))``
        ``body.attach_scan(generator.ct_scan)``
    """

    def __init__(
        self,
        *,
        source_root: str | Path | None = None,
        python_executable: str | Path | None = None,
        demographics: Mapping[str, Any] | None = None,
        seed: int | None = None,
        spacing: Iterable[float] | None = None,
        output_size: Iterable[int] | None = None,
        save_mem: bool = True,
    ) -> None:
        """Configure generation; nothing runs until ``to_anatomy_collection``.

        Args:
            source_root: Upstream checkout (default ``$NV_GENERATE_ROOT``).
            python_executable: Run inference in this interpreter instead of in-process.
            demographics: Patient characteristics that condition upstream's mask diffusion,
                e.g. ``{"age": 55, "sex": "M", "bmi": 24.5}``; see ``DEMOGRAPHICS``. They
                replace the default reference liver-size condition.
            seed: Seed for every generation (default: a fresh random seed per call).
            spacing / output_size: Output grid in mm and voxels (default: upstream
                ``configs/config_infer.json``, 256³ voxels at 1.5 x 1.5 x 2.0 mm).
            save_mem: Let MONAI's MAISI autoencoders empty the CUDA cache after every split and
                norm layer while decoding, in both the mask decode and the CT decode (upstream's
                default, ``True``). ``False`` skips those releases: the output is unchanged, but
                the process running inference keeps that memory reserved after decoding. On an x86
                RTX PRO 6000 (one patient) it took the CT decode from 4.2 to 2.1 s and the mask
                decode from 10.0 to 9.5 s, but with the ``expandable_segments:True`` that upstream
                inference sets in ``PYTORCH_CUDA_ALLOC_CONF`` the mask decode reserved the whole
                GPU (93.5 GiB, against 12.9 GiB by default). Set
                ``PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`` with it (upstream keeps a value
                already set): 26.7 GiB peak, same decode times. An experiment for aarch64 hosts
                (DGX Station GB300, DGX Spark), where the cohort run was measured far slower than
                on x86, these releases are the suspected cause, and the effect has not been
                measured (NVBug 7201623).
        """
        self.root = Path(source_root or os.environ.get("NV_GENERATE_ROOT", ".")).resolve()
        self.python_executable = python_executable
        self.demographics = None if demographics is None else _demographics(demographics)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32):
            raise ValueError("seed must be an integer in [0, 2**32)")
        self.options: dict[str, Any] = {} if self.demographics is None else {"demographics": self.demographics}
        for key, value, kind in (("spacing", spacing, float), ("output_size", output_size, int)):
            if value is not None:
                grid = [kind(v) for v in value]
                if len(grid) != 3 or not all(0 < v < np.inf for v in grid):
                    raise ValueError(f"{key} needs three positive values")
                self.options[key] = grid
        if not isinstance(save_mem, bool):
            raise ValueError("save_mem must be True or False")
        #: Whether MAISI empties the CUDA cache while decoding.
        self.save_mem = save_mem
        if not save_mem:
            self.options["save_mem"] = False  # Absent means upstream's default, so default options are unchanged.
        self._fixed_seed = seed
        self.seed: int | None = None
        self.ct_scan: ScanVolume | None = None
        self.label_image: SpatialImage | None = None
        #: Stage times and decode memory counters of the last generation (see ``_generate``), or None.
        self.generation_stats: dict[str, Any] | None = None

    def to_anatomy_collection(self, *, names: Iterable[str] | None = None) -> AnatomyCollection:
        """Generate a patient (fresh random seed unless one was given) and mesh ``names`` (default: all)."""
        from .scan_volume import from_nifti

        self.ct_scan = self.label_image = self.generation_stats = None
        if not (self.root / "scripts/inference.py").is_file():
            raise ImportError("NV-Generate-CTMR source is missing: clone "
                              "https://github.com/NVIDIA-Medtech/NV-Generate-CTMR and pass source_root.")
        labels = json.loads((self.root / "configs/label_dict.json").read_text())
        labelmap = {value: name for name, value in labels.items()}
        _supported(labelmap, names)
        commit = _checkout_commit(self.root)
        if commit is not None and commit != NV_GENERATE_COMMIT:
            warnings.warn(f"NV-Generate-CTMR checkout is at {commit[:12]}; this package is tested with "
                          f"{NV_GENERATE_COMMIT[:12]} (NV_GENERATE_COMMIT)", stacklevel=2)
        self.seed = seed = secrets.randbits(32) if self._fixed_seed is None else self._fixed_seed
        options = json.dumps(self.options)
        with TemporaryDirectory(prefix="patient-nvgenerate-") as temp:
            mask_path, ct_path = Path(temp) / "mask.nii.gz", Path(temp) / "ct.nii.gz"
            if self.python_executable is None:
                with _backend(self.root):
                    _generate(seed, mask_path, ct_path, options)
            else:
                code = inspect.getsource(_generate) + "\nimport sys\n_generate(*sys.argv[1:])\n"
                subprocess.run([str(self.python_executable), "-c", code, str(seed), str(mask_path),
                                str(ct_path), options], cwd=self.root, check=True)
            stats_path = Path(temp) / "nvgenerate_stats.json"  # Written by _generate next to the mask.
            # Kept as soon as it is read, so callers still have it if loading or meshing fails below.
            self.generation_stats = json.loads(stats_path.read_text()) if stats_path.is_file() else None
            mask_image, ct_image = _load_nifti(mask_path), _load_nifti(ct_path)
            if mask_image.shape != ct_image.shape or not np.allclose(
                nifti_affine_m(mask_image), nifti_affine_m(ct_image)
            ):
                raise ValueError("Generated CT and segmentation must share their physical grid")
            scan = from_nifti(ct_path)
            scan.metadata["source"] = {
                "kind": "generated", "backend": "NV-Generate-CTMR", "seed": self.seed, "commit": commit,
                "demographics": None if self.demographics is None else dict(map(tuple, self.demographics)),
            }
            body = segmentation_anatomy(mask_image, labelmap, names=names)
            label_image = nib.Nifti1Image(np.asanyarray(mask_image.dataobj), mask_image.affine, mask_image.header)
        self.ct_scan, self.label_image = scan, label_image
        return body


class SimpleImporter:
    """Load named STL/OBJ meshes (XYZ meters; requires ``trimesh``) as anatomy, without resizing.

    Example:
        ``SimpleImporter({"liver": "liver.stl"}, mesh_to_body={"liver": placement}).to_anatomy_collection()``
    """

    def __init__(
        self,
        meshes: Mapping[str, str | Path],
        *,
        mesh_to_body: Mapping[str, ArrayLike] | None = None,
        body_to_imaging: ArrayLike | None = None,
    ) -> None:
        """Args: ``meshes`` name -> file; ``mesh_to_body`` optional rigid 4x4 per name (default
        identity); ``body_to_imaging`` optional registration stored on the collection."""
        if not meshes:
            raise ValueError("Provide at least one anatomy name and mesh path")
        self.meshes, self.transforms = dict(meshes), dict(mesh_to_body or {})
        self.body_to_imaging = body_to_imaging

    def to_anatomy_collection(self) -> AnatomyCollection:
        """Load every mesh; names are canonicalized and must be catalog names."""
        import trimesh

        names = {raw: canonical_name(raw) for raw in self.meshes}
        transforms = {canonical_name(n): value for n, value in self.transforms.items()}
        if len(set(names.values())) != len(names) or set(transforms) - set(names.values()):
            raise ValueError("Mesh names must be unique and every transform must name a mesh")
        body = AnatomyCollection.from_names(names.values())
        body.body_to_imaging = self.body_to_imaging
        for raw, name in names.items():
            if Path(self.meshes[raw]).suffix.lower() not in (".stl", ".obj"):
                raise ValueError("Supported mesh formats: .stl, .obj")
            mesh: Any = cast(Any, trimesh.load(str(self.meshes[raw]), force="scene", process=False)).to_geometry()
            structure = body.structures[name]
            structure.vertices, structure.faces = validate_triangles(mesh.vertices, mesh.faces.astype(np.int64), name=name)
            structure.local_to_body = rigid_transform(transforms.get(name, np.eye(4)))
            structure.local_to_world = structure.local_to_body.copy()
        return body
