# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic mesh cleanup, independent of patient workflows and agent SDKs.

VTK and trimesh (the ``pipeline`` extra) are imported when cleanup runs, so importing
the package does not require them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anatomy import MeshGeometry
from .geometry import polydata_arrays, triangle_polydata, validate_triangles

# Pass bands tried, in order, until smoothing keeps volume (or open-surface area) within 2%.
_FALLBACK_PASS_BANDS = (.03, .1, .3, .8, 1.5, 2.)


@dataclass(frozen=True)
class CleanupOptions:
    """Cleanup settings; zero disables hole filling or smoothing."""
    smoothing_iterations: int = 60
    hole_radius_mm: float = 2.0
    smoothing_pass_band: float = 0.01

    def __post_init__(self):
        values = [self.smoothing_iterations, self.hole_radius_mm, self.smoothing_pass_band]
        if (not np.isfinite(values).all() or min(values) < 0
                or int(self.smoothing_iterations) != self.smoothing_iterations
                or not 0 < self.smoothing_pass_band <= 2):
            raise ValueError("Iterations and hole radius must be nonnegative and finite; "
                             "smoothing pass band must be in (0, 2]")


@dataclass(frozen=True)
class CleanupResult:
    mesh: MeshGeometry
    measurements: dict


def _quality(mesh) -> dict:
    counts = np.bincount(mesh.edges_unique_inverse)
    return {
        "components": len(mesh.split(only_watertight=False, repair=False)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "watertight": bool(mesh.is_watertight),
        "euler_characteristic": int(mesh.euler_number),
        "p95_adjacent_normal_angle_deg": (float(np.percentile(np.degrees(mesh.face_adjacency_angles), 95))
                                           if len(mesh.face_adjacency) else None),
        "area_mm2": float(mesh.area * 1e6),
        "volume_mm3": float(abs(mesh.volume) * 1e9) if mesh.is_watertight else None,
    }


def _fill_holes(surface, radius_mm: float):
    import vtk

    repair = vtk.vtkFillHolesFilter()
    repair.SetInputData(surface)
    repair.SetHoleSize(radius_mm * 0.001)
    repair.Update()
    return repair.GetOutput()


def _smooth(surface, options: CleanupOptions):
    """Windowed-sinc smoothing at the requested pass band, backed off until the surface survives.

    A densely meshed scan supports strong filtering; a coarse CAD cylinder with only two
    vertex rings can collapse at that setting. Raising the pass band keeps such inputs
    instead of silently destroying them. Returns the surface and the pass band used.
    """
    import trimesh
    import vtk

    vertices, faces = polydata_arrays(surface)
    unsmoothed = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    baseline = abs(unsmoothed.volume) if unsmoothed.is_watertight else unsmoothed.area
    smooth = vtk.vtkWindowedSincPolyDataFilter()
    smooth.SetInputData(surface)
    smooth.SetNumberOfIterations(options.smoothing_iterations)
    smooth.NormalizeCoordinatesOn()
    smooth.BoundarySmoothingOff()
    smooth.FeatureEdgeSmoothingOff()
    smooth.NonManifoldSmoothingOff()
    requested = options.smoothing_pass_band
    for pass_band in sorted({requested, *(max(requested, band) for band in _FALLBACK_PASS_BANDS)}):
        smooth.SetPassBand(pass_band)
        smooth.Update()
        candidate = trimesh.Trimesh(vertices=polydata_arrays(smooth.GetOutput())[0], faces=faces, process=False)
        measured = abs(candidate.volume) if unsmoothed.is_watertight else candidate.area
        if (baseline > 0 and np.isfinite(candidate.vertices).all() and abs(measured / baseline - 1) <= .02
                and np.all(candidate.area_faces > 0)):
            return smooth.GetOutput(), pass_band
    raise ValueError('Smoothing could not preserve the input surface; disable or reduce smoothing')


def _repair(component, options: CleanupOptions):
    """Fill small holes in and smooth one connected piece; return it and its pass band."""
    import trimesh

    pass_band = options.smoothing_pass_band
    if options.hole_radius_mm or options.smoothing_iterations:
        surface = triangle_polydata(component.vertices, component.faces)
        if options.hole_radius_mm:
            surface = _fill_holes(surface, options.hole_radius_mm)
        if options.smoothing_iterations:
            surface, pass_band = _smooth(surface, options)
        vertices, faces = polydata_arrays(surface)
        component = trimesh.Trimesh(vertices=vertices, faces=faces, process=True, validate=True)
    component.fix_normals(multibody=True)
    return component, pass_band


def prepare_surface(mesh: MeshGeometry, options: CleanupOptions | None = None) -> CleanupResult:
    """Return a hole-filled, smoothed local-meter mesh without modifying the input.

    Each connected piece is processed on its own and every piece is kept: deciding which
    loose pieces to drop belongs to the export's mesh repair (``quality.repair``), which the
    workflow runs before and after cleanup. VTK's hole radius bounds a boundary loop; it is
    not a gap-bridging distance. Windowed-sinc smoothing suppresses voxel stepping with
    limited volume drift; lower pass bands remove more fine-scale variation. Returns
    before/after topology and surface measurements. Run before applying textures.
    """
    import trimesh

    options = options or CleanupOptions()
    if mesh.material is not None:
        raise ValueError("Prepare geometry before texturing")
    if mesh.vertices is None or mesh.faces is None:
        raise ValueError("Structure has no mesh")
    vertices, faces = validate_triangles(mesh.vertices, mesh.faces)
    source = trimesh.Trimesh(vertices=vertices, faces=faces, process=True, validate=True)
    # Largest piece first, so the output order does not depend on the input's face order.
    pieces = sorted(source.split(only_watertight=False, repair=False),
                    key=lambda piece: (-piece.area, tuple(piece.bounds.ravel())))
    if not pieces:
        raise ValueError('Structure has no nondegenerate surface')
    prepared, pass_bands = zip(*(_repair(piece, options) for piece in pieces))
    surface = trimesh.util.concatenate(list(prepared))
    assert isinstance(surface, trimesh.Trimesh)
    report = {"before": _quality(source), "after": _quality(surface),
              "smoothing_iterations": options.smoothing_iterations, "hole_radius_mm": options.hole_radius_mm,
              "smoothing_algorithm": "windowed_sinc", "smoothing_pass_band": max(pass_bands),
              "requested_smoothing_pass_band": options.smoothing_pass_band}
    return CleanupResult(MeshGeometry(np.asarray(surface.vertices), np.asarray(surface.faces)), report)
