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


class _Frames:
    """Fake renderer: each capture returns the next queued frame; counts captures and Kit updates."""

    def __init__(self, *frames):
        self.frames = list(frames)
        self.steps = 0
        self.updates = 0

    def step(self):
        self.steps += 1

    def get_data(self):
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    def update(self):
        self.updates += 1


def _rendered():
    np = pytest.importorskip("numpy")
    image = np.zeros((4, 4, 4), dtype=np.uint8)
    image[1:3, 1:3, :3] = 200
    image[..., 3] = 255
    return image


def _uniform(value=0):
    np = pytest.importorskip("numpy")
    return np.full((4, 4, 4), value, dtype=np.uint8)


def test_a_rendered_first_capture_is_used_without_extra_frames():
    frames = _Frames(_rendered())
    pixels = isaac_sim.capture_rendered(frames, frames.step, frames.get_data)
    assert pixels is frames.frames[0]
    assert (frames.steps, frames.updates) == (1, 0)


def test_a_blank_first_capture_is_retried_after_more_frames(capsys):
    """NVBug 7241647: the first capture after the stage loads can be blank; a later frame renders."""
    frames = _Frames(_uniform(), _rendered())
    pixels = isaac_sim.capture_rendered(frames, frames.step, frames.get_data, attempts=5, frames_between=3)
    assert isaac_sim._is_rendered(pixels)
    assert (frames.steps, frames.updates) == (2, 3)
    assert "captured on attempt 2 of 5" in capsys.readouterr().out


def test_a_view_that_stays_blank_still_fails_after_a_bounded_number_of_captures():
    frames = _Frames(_uniform())
    with pytest.raises(RuntimeError, match=r"Viewer produced an empty or uniform image \(4 captures\)"):
        isaac_sim.capture_rendered(frames, frames.step, frames.get_data, attempts=4, frames_between=2)
    assert (frames.steps, frames.updates) == (4, 6)


def test_the_viewer_defaults_allow_five_captures_ten_frames_apart():
    """``view_usd`` uses the defaults: the fifth capture is still used, and a sixth is never taken."""
    late = _Frames(*[_uniform()] * 4, _rendered())
    assert isaac_sim._is_rendered(isaac_sim.capture_rendered(late, late.step, late.get_data))
    assert (late.steps, late.updates) == (5, 40)
    blank = _Frames(_uniform())
    with pytest.raises(RuntimeError, match=r"\(5 captures\)"):
        isaac_sim.capture_rendered(blank, blank.step, blank.get_data)
    assert (blank.steps, blank.updates) == (5, 40)


def test_a_solid_colour_capture_is_not_a_rendered_image():
    """The old check took the std over all channels together, so a flat red frame passed."""
    np = pytest.importorskip("numpy")
    red = np.zeros((4, 4, 4), dtype=np.uint8)
    red[..., 0] = 255
    red[..., 3] = 255
    assert not isaac_sim._is_rendered(red)
    assert not isaac_sim._is_rendered(np.zeros((0, 0, 4), dtype=np.uint8))
    assert isaac_sim._is_rendered(_rendered())


def test_a_renderer_error_is_not_retried():
    frames = _Frames(_rendered())

    def broken():
        raise RuntimeError("renderer failed")

    with pytest.raises(RuntimeError, match="renderer failed"):
        isaac_sim.capture_rendered(frames, broken, frames.get_data)
    assert frames.updates == 0
