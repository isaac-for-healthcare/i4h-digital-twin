# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression against source-path workarounds: use isolated installed imports."""

import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_installed_meshing_from_unrelated_directory(tmp_path):
    # -I ignores environment path overrides and excludes the current directory.
    code = """
import sys
import numpy as np
from patient_digital_twin import SegmentationImporter
from patient_digital_twin.geometry import mask_to_mesh
from patient_digital_twin.export import export_to_usd, export_patient_twin
assert all(callable(f) for f in (export_to_usd, export_patient_twin))
vertices, faces = mask_to_mesh(np.ones((3, 3, 3)))
assert len(vertices) and len(faces)
body = SegmentationImporter(np.ones((3, 3, 3)), {1: "liver"}).to_anatomy_collection()
assert not body.structures["liver"].is_empty
assert not {"pxr", "trimesh", "vtk"} & sys.modules.keys()
print("installed patient mesher OK")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "installed patient mesher OK" in result.stdout


def test_pipeline_help_uses_installed_package(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "pipeline.py"
    result = subprocess.run(
        [sys.executable, "-I", str(example), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--source" in result.stdout and "--labels" in result.stdout


def test_files_run_as_scripts_load_without_the_package(tmp_path):
    # Blender and the texture worker run these files directly, outside patient_digital_twin.
    from patient_digital_twin.agent.runtime import STARTUP_SCRIPT
    from patient_digital_twin.agent.session import WORKER as BLENDER_WORKER
    from patient_digital_twin.texturing import WORKER as TEXTURE_WORKER

    for script in (STARTUP_SCRIPT, BLENDER_WORKER, TEXTURE_WORKER):
        result = subprocess.run(
            [sys.executable, "-I", "-c", f"import runpy; runpy.run_path({str(script)!r}, run_name='standalone')"],
            cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, f"{script.name}: {result.stderr}"


def test_root_package_declares_every_patient_dependency():
    # The root package ships patient_digital_twin too, so `pip install .` needs its dependencies,
    # and its "patient-" extras mirror the module's extras.
    tomllib = pytest.importorskip("tomllib")
    module = Path(__file__).resolve().parents[1]
    patient, aggregate = (tomllib.loads(path.read_text(encoding="utf-8"))["project"]
                          for path in (module / "pyproject.toml", module.parent / "pyproject.toml"))
    missing = set(patient["dependencies"]) - set(aggregate["dependencies"])
    assert not missing, f"root pyproject.toml lacks patient-digital-twin dependencies: {sorted(missing)}"

    def aggregate_name(requirement):
        # patient-digital-twin[a,b] becomes digital-twin[patient-a,patient-b].
        return re.sub(r"patient-digital-twin\[([^\]]+)\]", lambda match: "digital-twin[" + ",".join(
            "patient-" + extra for extra in match[1].split(",")) + "]", requirement)

    expected = {("dev" if name == "dev" else "patient-" + name): list(map(aggregate_name, requirements))
                for name, requirements in patient["optional-dependencies"].items()}
    assert aggregate["optional-dependencies"] == expected
