# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line pipeline: run NV-Segment or NV-Generate and export a patient digital twin.

``python -m patient_digital_twin --source nvsegment --input ct.nii.gz --classes aorta
--bundle-root <bundle> --format bundle --output out/`` segments a CT (NIfTI, DICOM
directory, or ``volume.yaml``), meshes only the requested classes, extracts missing
vessel centerlines, attaches the CT, and writes a USD file or a schema-2 bundle.
``--source nvgenerate`` synthesizes the CT instead, optionally for given patient
characteristics (``--demographics age=55 sex=F bmi=31``) and ``--seed``. Run with
``--help`` for all options.

Main functions:

- ``run_pipeline``: the whole pipeline as a keyword-only Python call (used by
  i4h-workflows); raises ``ValueError``/``FileExistsError`` before inference for bad options.
- ``parser`` / ``main``: the argparse front end.
- ``class_names``: parse and validate ``--classes`` values into catalog names.
- ``demographic``: parse one ``--demographics`` ``KEY=VALUE`` item.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml
from nibabel.filebasedimages import ImageFileError

from . import scan_volume
from ._refinement_cli import add_refinement_arguments, pop_refinement_workflow
from ._workflow_checkpoint import Checkpoint
from .agent import BACKENDS, BLENDER_MODES, AssetValidationError
from .anatomy import CATALOG, canonical_name, is_vessel
from .body import HumanBody
from .export import USD_SUFFIXES
from .geometry import CENTERLINE_SPACING_M
from .importers import NVGenerateImporter, NVSegmentImporter
from .scan_volume import ScanVolume
from .setup import main as setup_main
from .workflow import PatientWorkflow


def class_names(values: str | Iterable[str]) -> tuple[str, ...]:
    """Parse class names separated by spaces or commas into unique canonical catalog names.

    Example:
        ``class_names(["aorta,liver", "Left Kidney"]) == ("aorta", "liver", "kidney_left")``
    """
    values = [values] if isinstance(values, str) else values
    names = tuple(dict.fromkeys(canonical_name(p.strip()) for v in values for p in v.split(",") if p.strip()))
    if not names:
        raise ValueError("Provide at least one anatomical class")
    if unknown := set(names) - CATALOG.keys():
        raise ValueError(f"Unknown anatomical classes: {sorted(unknown)}")
    return names


def demographic(text: str) -> tuple[str, str | float]:
    """Parse one ``--demographics`` item: ``sex=F`` stays text, other values become numbers.

    Example:
        ``demographic("bmi=24.5") == ("bmi", 24.5)``
    """
    key, separator, value = (part.strip() for part in text.partition("="))
    if not separator or not key or not value:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    if key.lower() == "sex":
        return "sex", value
    try:
        return key.lower(), float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{key} must be a number, got {value!r}") from None


def _load_scan(input: Path, series_uid: str | None) -> ScanVolume:
    """Read a DICOM directory (LPS mm), ``volume.yaml`` artifact, or NIfTI as a native ScanVolume."""
    if input.is_dir():
        conversion = scan_volume.Conversion(world_frame="LPS", world_unit="mm")
        return scan_volume.from_dicom(input, series_uid=series_uid, conversion=conversion)
    if input.suffix in {".yaml", ".yml"}:
        return scan_volume.load_artifact(input)
    if input.is_file() and input.name.lower().endswith((".nii", ".nii.gz")):
        return scan_volume.from_nifti(input)
    raise ValueError("input must be a DICOM directory, .nii/.nii.gz image, or volume.yaml")


def run_pipeline(
    *,
    source: str,
    classes: str | Iterable[str],
    output: str | Path,
    input: str | Path | None = None,
    format: str = "usd",
    modality: str = "CT",
    bundle_root: str | Path | None = None,
    source_root: str | Path | None = None,
    centerline_spacing_mm: float = CENTERLINE_SPACING_M * 1000,
    series_uid: str | None = None,
    demographics: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
    seed: int | None = None,
    save_mem: bool = True,
    workflow: PatientWorkflow | None = None,
    allow_disconnected_centerline: bool = False,
) -> Path:
    """Run NV-Segment or NV-Generate and export only the requested anatomy.

    Args:
        source: ``"nvsegment"`` (requires ``input``) or ``"nvgenerate"`` (no ``input``).
        classes: Catalog class names, or "all" for every detected supported structure.
        output: New ``.usd/.usda/.usdc`` file for ``format="usd"``, or new directory for ``"bundle"``.
        input: CT/MR NIfTI, DICOM CT directory, or ``volume.yaml``.
        format: ``"usd"`` or ``"bundle"`` (bundle needs CT and at least one vessel class).
        modality: ``"CT"`` or ``"MR"`` (MR is USD-only, without embedded imaging).
        bundle_root / source_root: backend model checkouts; workers use the active Python.
        centerline_spacing_mm: Voxel size for vessel centerline extraction.
        series_uid: DICOM series to use when a directory contains several.
        demographics / seed: nvgenerate only. Patient characteristics such as
            ``{"age": 55, "sex": "F", "bmi": 31}`` (see ``NVGenerateImporter``) and a fixed seed.
        save_mem: nvgenerate only. ``False`` stops the mask and CT decodes from emptying the CUDA
            cache after every layer (``NVGenerateImporter`` ``save_mem``; an experiment for DGX Station and DGX Spark).
        workflow: Optional ``PatientWorkflow`` that refines the body and writes the output instead.
        allow_disconnected_centerline: Publish a bundle whose navigation centerline has more than
            one component, with a warning, instead of refusing it. For consumers that handle
            disconnected graphs themselves (i4h-workflows builds the legacy solver's vessel wall
            from the piece the catheter route runs through); the manifest records the count as
            ``quality.centerline_components``.

    Returns:
        The written USD path, or the bundle's ``patient_twin.yaml``.

    Example:
        ``run_pipeline(source="nvsegment", input="ct.nii.gz", classes=["aorta"], bundle_root=root,
        format="bundle", output="out")``
    """
    values = [classes] if isinstance(classes, str) else list(classes)
    all_classes = values == ['all']
    names, modality = (() if all_classes else class_names(values)), modality.upper()
    vessel_names = tuple(n for n in names if is_vessel(n))
    output = Path(output).expanduser().resolve()
    for failed, message in (
        (source not in {"nvgenerate", "nvsegment"}, "source must be nvgenerate or nvsegment"),
        (modality not in {"CT", "MR"}, "modality must be CT or MR"),
        (format not in {"usd", "bundle"}, "format must be usd or bundle"),
        (not np.isfinite(centerline_spacing_mm) or centerline_spacing_mm <= 0,
         "centerline_spacing_mm must be finite and positive"),
        (format == "bundle" and modality != "CT", "bundle output requires CT in Hounsfield units"),
        (format == "bundle" and not all_classes and not vessel_names, "bundle output requires at least one vessel class"),
        (format == "usd" and output.suffix.lower() not in USD_SUFFIXES,
         "USD output must end with .usd, .usda or .usdc"),
        (source == "nvsegment" and input is None,
         "nvsegment requires --input pointing to a 3D NIfTI image, DICOM CT directory, or volume.yaml"),
        (source == "nvgenerate" and input is not None, "nvgenerate creates its own CT; omit --input"),
        (source == "nvgenerate" and modality != "CT", "nvgenerate currently generates CT only"),
        (source != "nvgenerate" and (demographics is not None or seed is not None),
         "demographics and seed apply to nvgenerate only"),
        (source != "nvgenerate" and not save_mem, "save_mem applies to nvgenerate only"),
        (allow_disconnected_centerline and format != "bundle",
         "allow_disconnected_centerline applies to bundle output only"),
    ):
        if failed:
            raise ValueError(message)
    if output.exists():
        raise FileExistsError(f"Use a new output path: {output}")
    scan: ScanVolume | None
    source_path = None
    if source == "nvsegment":
        input_path = Path(str(input)).expanduser().resolve()
        scan = _load_scan(input_path, series_uid)
        image = nib.Nifti1Image(scan.values_kji.transpose(2, 1, 0), scan.ijk_to_ras_m)
        image.header.set_xyzt_units("meter")
        segmenter = NVSegmentImporter(image, bundle_root=bundle_root, modality=modality,
                                      python_executable=sys.executable)
        anatomy = segmenter.to_anatomy_collection(names=None if all_classes else names)
        scan, source_path = (scan, str(input_path)) if modality == "CT" else (None, None)
    else:
        generator = NVGenerateImporter(source_root=source_root, python_executable=sys.executable,
                                       demographics=None if demographics is None else dict(demographics), seed=seed,
                                       save_mem=save_mem)
        anatomy = generator.to_anatomy_collection(names=None if all_classes else names)
        scan = generator.ct_scan
    if all_classes:
        names = tuple(n for n, structure in anatomy.structures.items() if not structure.is_empty)
        if not names:
            raise ValueError('No supported structures found in the model output')
        # Whole-patient selection does not request vessel navigation.
        anatomy.structures = {n: anatomy.structures[n] for n in names}
    if absent := [n for n in names if n not in anatomy.structures or anatomy.structures[n].is_empty]:
        raise ValueError(f"Requested classes have no mesh in the model output: {absent}")
    body = HumanBody(anatomy)
    if scan is not None:
        body.attach_scan(scan, source_path=source_path)
    connected = not allow_disconnected_centerline
    if workflow is not None:
        result = workflow.run(body, output, format=format, vessel_names=vessel_names,
                              centerline_spacing_mm=centerline_spacing_mm,
                              ct_exterior=format == 'bundle', require_connected_centerline=connected)
    else:
        if missing := [n for n in vessel_names if body.anatomy.structures[n].centerline is None]:
            body.extract_topology(names=missing, spacing_m=centerline_spacing_mm * 0.001)
        if format != "bundle":
            return body.export_to_usd(output)
        result = body.export_patient_twin(output, vessel_names=vessel_names, ct_exterior=True,
                                          require_connected_centerline=connected)
    if format == "bundle" and vessel_names and not connected:
        _warn_disconnected(result, vessel_names)
    return result


def _warn_disconnected(manifest: Path, vessel_names: Sequence[str]) -> None:
    """Print a warning when a bundle built with ``--allow-disconnected-centerline`` is disconnected."""
    count = (yaml.safe_load(manifest.read_text()).get("quality") or {}).get("centerline_components")
    if count is not None and count != 1:
        print(f"warning: navigation centerline for {', '.join(vessel_names)} has {count} components "
              f"(quality.centerline_components: {count} in {manifest}). The legacy catheter solver "
              "refuses a disconnected graph unless the runtime loading the bundle handles it; "
              "i4h-workflows builds the vessel wall from the piece the catheter route runs through.",
              file=sys.stderr)


def parser() -> argparse.ArgumentParser:
    """Build importer, exporter, and optional refinement argument groups."""
    result = argparse.ArgumentParser(description=__doc__,
        epilog='Prepare editing: patient-digital-twin setup. Resume: patient-digital-twin resume --workspace RUN_DIRECTORY')
    result.add_argument("--source", required=True, choices=("nvgenerate", "nvsegment"))
    result.add_argument("--input", type=Path, help="CT/MR NIfTI, DICOM CT directory, or volume.yaml (nvsegment)")
    result.add_argument("--classes", nargs="+", required=True, help="Named anatomy classes (spaces or commas), or all detected supported structures")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--series-uid", help="DICOM series to select when a directory contains several")
    result.add_argument("--format", choices=("usd", "bundle"), default="usd")
    result.add_argument("--modality", choices=("CT", "MR"), default="CT")
    result.add_argument("--bundle-root", type=Path, help="Inner NV-Segment-CTMR bundle directory")
    result.add_argument("--source-root", type=Path, help="NV-Generate-CTMR checkout")
    result.add_argument("--centerline-spacing-mm", type=float, default=CENTERLINE_SPACING_M * 1000)
    result.add_argument("--demographics", nargs="+", type=demographic, metavar="KEY=VALUE",
                        help="nvgenerate: patient characteristics, e.g. age=55 sex=F bmi=31 (bmi or weight)")
    result.add_argument("--seed", type=int, help="nvgenerate: fixed generation seed (default: random)")
    result.add_argument("--save-mem", action=argparse.BooleanOptionalAction, default=True,
                        help="nvgenerate: empty the CUDA cache after every layer of the mask and CT decodes, as "
                             "upstream does (default). --no-save-mem is an experiment for slow decodes on DGX "
                             "Station and DGX Spark; set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 with it "
                             "(with upstream's expandable segments it reserved the whole GPU on x86)")
    result.add_argument("--allow-disconnected-centerline", action="store_true",
                        help="bundle: publish a navigation centerline with several components, with a warning, "
                             "instead of failing (for consumers that handle disconnected graphs)")
    add_refinement_arguments(result)
    return result


_RESUME_SESSION_FLAGS = {
    'backend': 'backend',
    'model': 'model',
    'effort': 'effort',
    'blender_mode': 'blender_mode',
    'timeout': 'timeout_s',
    'max_turns': 'max_turns',
    'budget_usd': 'budget_usd',
    'token_budget': 'token_budget',
    'max_repairs': 'max_repairs',
    'allow_blender_code': 'allow_blender_code',
}


def _resume_parser() -> argparse.ArgumentParser:
    resume = argparse.ArgumentParser(
        prog='patient-digital-twin resume',
        description='Resume the full patient pipeline from its checkpoint',
    )
    resume.add_argument('--workspace', type=Path, required=True)
    resume.add_argument('--output', type=Path)
    resume.add_argument('--edited-asset', type=Path, help='Already published editor USD to continue from')
    resume.add_argument('--backend', choices=BACKENDS)
    resume.add_argument('--model')
    resume.add_argument('--effort')
    resume.add_argument('--blender-mode', choices=BLENDER_MODES)
    resume.add_argument('--timeout', type=float)
    resume.add_argument('--max-turns', type=int)
    resume.add_argument('--budget-usd', type=float)
    resume.add_argument('--token-budget', type=int)
    resume.add_argument('--max-repairs', type=int)
    resume.add_argument('--allow-blender-code', action='store_true', default=None,
                        help='Permit unsandboxed Python in Blender')
    resume.add_argument('prompt', nargs='?', help='Optional recovery instructions for a resumed agent edit')
    return resume


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: run the pipeline and print the output path.

    ``setup`` and ``resume`` subcommands prepare editing and continue a refinement run.
    Option errors exit with status 2 (argparse). An input image that cannot be read, such as an
    un-fetched Git LFS pointer, ends in one ``error:`` line and status 1 instead of a traceback.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'setup':
        return setup_main(argv[1:])
    resuming = bool(argv and argv[0] == 'resume')
    cli = _resume_parser() if resuming else parser()
    try:
        if resuming:
            args = cli.parse_args(argv[1:])
            overrides = {
                field: getattr(args, flag)
                for flag, field in _RESUME_SESSION_FLAGS.items()
                if getattr(args, flag) is not None
            }
            if args.prompt:
                overrides['prompt'] = args.prompt
            result = PatientWorkflow.resume(
                args.workspace, output=args.output, edited_asset=args.edited_asset, agent_overrides=overrides
            )
            if result.suffix == '.yaml':  # A bundle manifest; resume never runs run_pipeline's warning.
                export = Checkpoint.load(Path(args.workspace).expanduser().resolve()).state['export']
                if export['vessel_names'] and not export.get('require_connected_centerline', False):
                    _warn_disconnected(result, export['vessel_names'])
        else:
            options = vars(cli.parse_args(argv))
            workflow = pop_refinement_workflow(options)
            result = run_pipeline(**options, workflow=workflow)
    except ImageFileError as exc:
        print(f"error: cannot read the input image: {exc} (a Git LFS pointer or an interrupted download?)",
              file=sys.stderr)
        return 1
    except AssetValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as exc:
        cli.error(str(exc))
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
