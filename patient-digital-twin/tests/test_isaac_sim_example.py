# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""examples/isaac_sim.py launches Kit with the DL denoiser off where the GPU cannot create it (NVBug 7176728)."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "isaac_sim.py"
SPEC = importlib.util.spec_from_file_location("pdt_isaac_sim_example", EXAMPLE)
isaac_sim = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(isaac_sim)


@pytest.mark.parametrize("caps", [["10.3"], ["10.0"], ["8.9", "10.3"]])
def test_the_dl_denoiser_is_off_on_gpus_that_cannot_create_it(monkeypatch, caps):
    monkeypatch.setattr(isaac_sim, "_gpu_compute_capabilities", lambda: caps)
    assert isaac_sim.kit_extra_args() == [isaac_sim.DL_DENOISER_OFF]


@pytest.mark.parametrize("caps", [[], ["8.9"], ["9.0"], ["12.0"], ["12.1"]])
def test_other_gpus_launch_kit_as_before(monkeypatch, caps):
    monkeypatch.setattr(isaac_sim, "_gpu_compute_capabilities", lambda: caps)
    assert isaac_sim.kit_extra_args() == []


def test_without_nvidia_smi_nothing_is_added(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(isaac_sim.subprocess, "run", missing)
    assert isaac_sim.kit_extra_args() == []


def test_view_launches_simulation_app_with_the_settings(monkeypatch, tmp_path):
    """The setting must reach Kit at launch: applied after start-up, the first frames already fail."""
    launched = {}

    class Launched(Exception):
        pass

    def simulation_app(config):
        launched.update(config)
        raise Launched

    monkeypatch.setitem(sys.modules, "isaacsim", types.SimpleNamespace(SimulationApp=simulation_app))
    monkeypatch.setattr(isaac_sim, "_gpu_compute_capabilities", lambda: ["10.3"])
    stage = tmp_path / "s0011.usdc"
    stage.write_bytes(b"")
    with pytest.raises(Launched):
        isaac_sim.view_usd(stage, headless=True, frames=1)
    assert launched["extra_args"] == [isaac_sim.DL_DENOISER_OFF]
    assert launched["headless"] is True


class _App:
    """Records how the viewer closes Isaac Sim; the real close() ends the process (os._exit)."""

    def __init__(self, config):
        self.closes = []

    def close(self, **kwargs):
        self.closes.append(kwargs)


def _view_failing_inside_isaac_sim(monkeypatch, tmp_path):
    """Run view_usd with a SimulationApp whose Kit modules are missing, so the view fails after launch."""
    apps = []

    def simulation_app(config):
        apps.append(_App(config))
        return apps[-1]

    monkeypatch.setitem(sys.modules, "isaacsim", types.SimpleNamespace(SimulationApp=simulation_app))
    monkeypatch.setitem(sys.modules, "omni", None)
    monkeypatch.setattr(isaac_sim, "_gpu_compute_capabilities", lambda: [])
    stage = tmp_path / "s0011.usdc"
    stage.write_bytes(b"")
    with pytest.raises(ImportError):
        isaac_sim.view_usd(stage, headless=True, frames=1)
    return apps[0]


def test_a_failed_view_closes_isaac_sim_with_exit_code_1(monkeypatch, tmp_path):
    """close() ends the process, so the exit code must be given to it, not left to the exception (NVBug 7196603)."""
    app = _view_failing_inside_isaac_sim(monkeypatch, tmp_path)
    assert app.closes == [{"exit_code": 1}]


def test_a_failed_view_prints_its_traceback_before_closing(monkeypatch, tmp_path, capsys):
    """The error must be on the console before close() ends the process (NVBug 7196603)."""
    _view_failing_inside_isaac_sim(monkeypatch, tmp_path)
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err
    assert "ImportError" in err or "ModuleNotFoundError" in err
