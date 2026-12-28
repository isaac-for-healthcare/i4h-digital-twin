# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export s0011 anatomy to USD, then view it with an installed Isaac Sim runtime.

``python examples/isaac_sim.py export out.usdc --anatomy aorta liver --with-ct`` meshes the
bundled s0011 masks (``generate_body``); ``<isaac-sim>/python.sh examples/isaac_sim.py view
out.usdc`` opens the stage in Isaac Sim with a session-only light and camera (``view_usd``),
optionally headless for a fixed number of frames with a PNG screenshot.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent / "data/s0011"
RESOLUTION = (960, 720)
#: Isaac Sim starts with its DL denoiser (DLSS Ray Reconstruction) on. NGX cannot create it on
#: compute capability 10.x GPUs (B200, DGX Station GB300) with drivers before R615 (NVBug
#: 6938872); every frame's render then fails and no screenshot is written (NVBug 7176728).
DL_DENOISER_OFF = "--/rtx-transient/dldenoiser/enabled=false"
NO_DL_DENOISER_MAJORS = ("10",)
#: The first capture after the stage loads can come back blank while the renderer is still starting
#: ("Timeout waiting for viewport"); a later frame of the same view renders (NVBug 7241647).
CAPTURE_ATTEMPTS = 5
FRAMES_BETWEEN_CAPTURES = 10


def _gpu_compute_capabilities() -> list[str]:
    """Compute capability of every GPU ``nvidia-smi`` lists, e.g. ``["10.3"]``; none without it."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def kit_extra_args() -> list[str]:
    """Kit settings the viewer launches with: the DL denoiser off when a GPU cannot create it.

    Kit renders on every GPU it sees, so one such GPU is enough.
    """
    if any(cap.split(".", 1)[0] in NO_DL_DENOISER_MAJORS for cap in _gpu_compute_capabilities()):
        return [DL_DENOISER_OFF]
    return []


def _is_rendered(pixels) -> bool:
    """True when an RGB(A) capture has content: not empty and some RGB channel varies across the image."""
    if pixels.size == 0:
        return False
    rgb = pixels[..., :3].reshape(-1, 3)
    return bool((rgb.std(axis=0) > 0).any())


def capture_rendered(app, step, get_data, *, attempts: int = CAPTURE_ATTEMPTS, frames_between: int = FRAMES_BETWEEN_CAPTURES):
    """Capture a frame with ``step()`` + ``get_data()``; when it is blank, render more frames and capture again.

    Raises the viewer's blank-image error when all ``attempts`` captures are empty or uniform.
    """
    for attempt in range(1, attempts + 1):
        step()
        pixels = get_data()
        if _is_rendered(pixels):
            if attempt > 1:
                print(f"Viewer capture was blank {attempt - 1} time(s); captured on attempt {attempt} of {attempts}", flush=True)
            return pixels
        if attempt < attempts:
            for _ in range(frames_between):
                app.update()
    raise RuntimeError(f"Viewer produced an empty or uniform image ({attempts} captures)")


def generate_body(output: str | Path, *, names: Sequence[str] = ("aorta",), with_ct: bool = False) -> Path:
    """Mesh the named s0011 masks, optionally embed the matching CT, and write a USD; returns its path."""
    # `view` runs under Isaac Sim's Python, which need not have this package installed.
    from patient_digital_twin import HumanBody, SegmentationImporter
    from patient_digital_twin.scan_volume import from_nifti

    body = HumanBody(SegmentationImporter(SAMPLE / "segmentations", names=names).to_anatomy_collection())
    if with_ct:
        body.attach_scan(from_nifti(SAMPLE / "ct.nii.gz"))
    return body.export_to_usd(output)


def view_usd(path: str | Path, *, headless: bool = False, frames: int = 0, screenshot: str | Path | None = None) -> None:
    """Open a patient USD in Isaac Sim and frame its anatomy; lighting/camera edits stay session-only.

    ``frames=0`` runs until the window closes (not allowed headless); ``screenshot`` saves a PNG.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if frames < 0 or (headless and frames == 0):
        raise ValueError("Headless viewing requires a positive --frames limit")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": headless, "width": RESOLUTION[0], "height": RESOLUTION[1], "extra_args": kit_extra_args()}
    )
    try:
        # Kit modules can only be imported once the application is running.
        import omni.usd
        from isaacsim.core.utils.stage import is_stage_loading, open_stage
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import Gf, Usd, UsdGeom, UsdLux

        if not open_stage(str(path)):
            raise RuntimeError(f"Could not open USD stage: {path}")
        for _ in range(2000):
            app.update()
            if not is_stage_loading():
                break
        else:
            raise TimeoutError("USD stage did not finish loading")
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/HumanBody")
        if not root.IsValid():
            raise ValueError("Expected a HumanBody export with /HumanBody")
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(root).ComputeAlignedRange()
        if bounds.IsEmpty():
            raise ValueError("Patient stage has no visible geometry")
        center = bounds.GetMidpoint()
        unit = UsdGeom.GetStageMetersPerUnit(stage)
        radius = max(bounds.GetSize().GetLength() / 2, 0.005 / unit)
        # Camera coordinates and clip planes use stage units, which can be mm or m.
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdLux.DomeLight.Define(stage, "/ViewerLight").CreateIntensityAttr(500)
        camera = UsdGeom.Camera.Define(stage, "/ViewerCamera")
        half_fov = math.atan(min(camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()) / (2 * camera.GetFocalLengthAttr().Get()))
        distance = 1.2 * radius / math.sin(half_fov)
        offset = distance / math.sqrt(3)
        eye = center + Gf.Vec3d(offset, -offset, offset)
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.CreateClippingRangeAttr(Gf.Vec2f(distance / 10000, distance * 10))
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = camera.GetPath()
        if screenshot is not None:
            import omni.replicator.core as rep
            from PIL import Image

            product = rep.create.render_product(str(camera.GetPath()), RESOLUTION)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            try:
                pixels = capture_rendered(app, lambda: rep.orchestrator.step(rt_subframes=8), rgb.get_data)
                screenshot = Path(screenshot)
                screenshot.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(screenshot)
            finally:
                rgb.detach(product)
                product.destroy()
        rendered = 0
        while app.is_running() and (not frames or rendered < frames):
            app.update()
            rendered += 1
        print(f"Viewed {path}: {rendered} frames, metersPerUnit={unit}, bounds={bounds}", flush=True)
    except BaseException:
        # SimulationApp.close() ends the process itself (os._exit with /app/fastShutdown), so an
        # exception in flight never reaches Python's handler: the view would end with exit code 0
        # and no message. Print it and exit non-zero here (NVBug 7196603).
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        app.close(exit_code=1)
        raise
    app.close()


def main() -> None:
    """CLI entry point for the ``export`` and ``view`` actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "view"))
    parser.add_argument("usd", type=Path, help="Output/input USD path")
    parser.add_argument("--anatomy", nargs="+", default=["aorta"], help="s0011 masks to export")
    parser.add_argument("--with-ct", action="store_true", help="Embed native HU CT during export")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Viewer frame limit; 0 runs until closed")
    parser.add_argument("--screenshot", type=Path, help="Save a rendered PNG (requires Pillow)")
    args = parser.parse_args()
    if args.action == "export":
        print(generate_body(args.usd, names=args.anatomy, with_ct=args.with_ct))
    else:
        view_usd(args.usd, headless=args.headless, frames=args.frames, screenshot=args.screenshot)


if __name__ == "__main__":
    main()
