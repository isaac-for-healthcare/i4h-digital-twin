# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference and CT preparation plus geometric completion checks for agent edits."""
from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, overload

import numpy as np

from ..anatomy import is_vessel
from ..geometry import transform_points
from ..references import load_references
from ..scan_volume import load_artifact
from .blender import (
    SCAN_BOUNDARY_EXITS_FILE,
    SCAN_BOUNDARY_VOXELS,
    scan_boundary_faces,
    validate_boundary_exit,
)
from .prompts import reference_prompt, scan_vessel_prompt


@overload
def _load_ct(
    workspace: Path, settings: dict, *, include_values: Literal[True]
) -> tuple[np.ndarray, str, tuple[int, ...], np.ndarray, float] | None: ...


@overload
def _load_ct(
    workspace: Path, settings: dict, *, include_values: Literal[False]
) -> tuple[None, str, tuple[int, ...], np.ndarray, float] | None: ...


def _load_ct(
    workspace: Path, settings: dict, *, include_values: bool
) -> tuple[np.ndarray | None, str, tuple[int, ...], np.ndarray, float] | None:
    """Return ``(values, axes, shape, array_index_to_scan, meters_per_unit)`` for the patient's CT, or ``None``."""
    from pxr import Usd, UsdGeom

    manifest = settings.get('manifest')
    if manifest is not None:
        volume_meta = manifest.get('artifacts', {}).get('volume_metadata')
        if not volume_meta:
            return None
        scan = load_artifact(Path(settings['source']).parent / volume_meta)
        to_scan = np.asarray(scan.metadata['output']['array_index_to_world'], dtype=float)
        shape = tuple(int(n) for n in scan.values.shape)
        return (scan.values if include_values else None), scan.array_axes, shape, to_scan, float(scan.meters_per_unit)
    stage = Usd.Stage.Open(str(workspace / 'original.usdc'))
    ct = stage.GetPrimAtPath('/HumanBody/Imaging/CT') if stage else None
    if not ct:
        return None
    shape = tuple(int(n) for n in ct.GetAttribute('ct:shape').Get())
    axes = str(ct.GetAttribute('ct:arrayOrder').Get())
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    to_scan = np.array(ct.GetAttribute('ct:arrayIndexToScan').Get(), dtype=float).T
    values = np.asarray(ct.GetAttribute('ct:hu').Get(), dtype=np.float32).reshape(shape) if include_values else None
    return values, axes, shape, to_scan, units


def _store_scan_bounds(settings: dict, shape: tuple[int, ...], to_scan: np.ndarray, units: float) -> np.ndarray:
    to_blender = np.diag([units, units, units, 1.0]) @ to_scan
    settings['scan_bounds'] = dict(
        shape=list(shape),
        array_index_to_scan=to_scan.tolist(),
        array_index_to_blender_m=to_blender.tolist(),
        tolerance_voxels=SCAN_BOUNDARY_VOXELS,
    )
    return to_blender


def _record_scan_bounds(workspace: Path, settings: dict) -> None:
    """Store CT scan boundary geometry in ``settings`` when a CT volume is present."""
    if settings.get('scan_bounds') is None and (ct := _load_ct(workspace, settings, include_values=False)) is not None:
        _, _, shape, to_scan, units = ct
        _store_scan_bounds(settings, shape, to_scan, units)


def prepare_references(workspace: Path, references: Mapping, include_major_branches: bool = False, *,
                       operation: str | None = None, settings: dict | None = None) -> str:
    """Copy each reference GLB into the workspace and return its task instructions."""
    loaded = load_references(references, include_major_branches)
    persist = settings is None
    active = json.loads((workspace / 'edit.json').read_text()) if settings is None else settings
    records = {}
    for organ, item in loaded.items():
        target = '/HumanBody/Anatomy/' + organ
        if target not in active['paths']:
            raise ValueError(f'Reference target is not in the patient asset: {organ}')
        folder = workspace / 'references' / organ
        folder.mkdir(parents=True, exist_ok=True)
        model = folder / 'reference.glb'
        shutil.copy2(item['model'], model)
        records[organ] = dict(id=item['id'], target=target, file=str(model), nodes=item['nodes'],
                              branches=item['branches'], description=item.get('description', ''))
    active['references'] = records
    active['completion'] = dict(include_major_branches=include_major_branches,
                                require_connected=operation not in {'refine', 'texture'},
                                require_colon_shape=operation not in {'refine', 'texture'})
    _record_scan_bounds(workspace, active)
    if persist:
        (workspace / 'edit.json').write_text(json.dumps(active))
    return reference_prompt(records, operation, include_major_branches)


def prepare_scan_vessels(workspace: Path, vessels, *, settings: dict | None = None) -> str:
    """Give the agent the patient's CT for vessels completed without a reference; return their instructions."""
    persist = settings is None
    active = json.loads((workspace / 'edit.json').read_text()) if settings is None else settings
    targets = {name: '/HumanBody/Anatomy/' + name for name in vessels}
    if missing := [name for name, target in targets.items() if target not in active['paths']]:
        raise ValueError(f'Vessel target is not in the patient asset: {missing}')
    _write_ct(workspace, active)
    active['scan_vessels'] = targets
    active.setdefault('completion', dict(require_connected=True))
    if persist:
        (workspace / 'edit.json').write_text(json.dumps(active))
    return scan_vessel_prompt(list(targets), str(workspace / 'ct.npy'), str(workspace / 'ct.json'))


def _write_ct(workspace: Path, settings: dict) -> None:
    """Save the CT in Hounsfield units with the matrix from its array indices to Blender meters."""
    ct = _load_ct(workspace, settings, include_values=True)
    if ct is None:
        raise ValueError('Completing a vessel without an anatomy reference needs the CT in the asset')
    values, axes, shape, to_scan, units = ct
    to_blender = _store_scan_bounds(settings, shape, to_scan, units)
    np.save(workspace / 'ct.npy', np.clip(np.rint(values), -32768, 32767).astype(np.int16), allow_pickle=False)
    record = dict(file='ct.npy', units='HU', array_axes=axes, array_index_to_blender_m=to_blender.tolist())
    (workspace / 'ct.json').write_text(json.dumps(record, indent=2) + '\n')


def _load_boundary_exits(settings: dict, workspace: Path | None) -> dict[str, dict]:
    exits = dict(settings.get('scan_boundary_exits') or {})
    if workspace is not None:
        path = workspace / SCAN_BOUNDARY_EXITS_FILE
        if path.is_file():
            loaded = json.loads(path.read_text())
            if not isinstance(loaded, dict):
                raise ValueError(f'{SCAN_BOUNDARY_EXITS_FILE} must contain a JSON object')
            exits.update(loaded)
    return exits


def _check_component_quality(organ: str, component, *, require_genus_zero: bool) -> None:
    """Reject open, non-manifold, inconsistently wound, or handle-ridden completed surfaces."""
    edge_counts = np.bincount(component.edges_unique_inverse)
    boundary_edges = int(np.count_nonzero(edge_counts == 1))
    nonmanifold_edges = int(np.count_nonzero(edge_counts > 2))
    if boundary_edges or nonmanifold_edges or not component.is_winding_consistent:
        raise ValueError(
            f'{organ}: completion requires a closed, manifold, consistently oriented surface '
            f'(boundary_edges={boundary_edges}, nonmanifold_edges={nonmanifold_edges}, '
            f'winding_consistent={bool(component.is_winding_consistent)})'
        )
    if require_genus_zero and component.euler_number != 2:
        raise ValueError(
            f'{organ}: completion requires a watertight, consistently oriented genus-zero surface; '
            f'repair holes/handles before publishing (Euler characteristic {component.euler_number})'
        )


def validate_completion(stage, settings: dict, *, workspace: Path | None = None) -> None:
    """Verify completed targets remain present, visible, manifold, and connected (unless scan-boundary clipped)."""
    import trimesh
    from pxr import UsdGeom

    targets = {organ: reference['target'] for organ, reference in settings.get('references', {}).items()}
    targets.update(settings.get('scan_vessels', {}))
    require_connected = settings.get('completion', {}).get('require_connected', True)
    require_colon_shape = settings.get('completion', {}).get('require_colon_shape', False)
    scan_bounds = settings.get('scan_bounds')
    exits = _load_boundary_exits(settings, workspace)
    if unknown := sorted(set(exits) - set(targets)):
        raise ValueError(f'Scan-boundary exit recorded for non-target anatomy: {unknown}')

    cache = UsdGeom.XformCache()
    for organ, target in targets.items():
        mesh = UsdGeom.Mesh.Get(stage, target)
        if not mesh or mesh.ComputeVisibility() == 'invisible':
            raise ValueError(f'Completed target must be present and visible: {organ}')
        if not require_connected:
            if organ in exits:
                raise ValueError(f'{organ}: scan-boundary exit applies only to completion/repair tasks')
            continue
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        # Exact coordinate welding ignores UV seam duplication without bridging gaps.
        points, inverse = np.unique(vertices, axis=0, return_inverse=True)
        surface = trimesh.Trimesh(points, inverse[faces], process=False)
        # Check non-manifold edges before splitting: trimesh.split() splits along >2-face edges.
        edge_counts = np.bincount(surface.edges_unique_inverse)
        if nonmanifold_edges := int(np.count_nonzero(edge_counts > 2)):
            boundary_edges = int(np.count_nonzero(edge_counts == 1))
            raise ValueError(
                f'{organ}: completion requires a closed, manifold, consistently oriented surface '
                f'(boundary_edges={boundary_edges}, nonmanifold_edges={nonmanifold_edges}, '
                f'winding_consistent={bool(surface.is_winding_consistent)})'
            )
        components = surface.split(only_watertight=False, repair=False)
        local_to_world = np.array(cache.GetLocalToWorldTransform(mesh.GetPrim()), dtype=float).T

        if organ in exits:
            if scan_bounds is None:
                raise ValueError(f'{organ}: scan-boundary exit requires CT scan bounds in the asset')
            entry = exits[organ]
            reason = entry.get('reason', '') if isinstance(entry, Mapping) else str(entry)
            comp_faces = [
                scan_boundary_faces(transform_points(comp.vertices, local_to_world), scan_bounds)
                for comp in components
            ]
            validate_boundary_exit(organ, reason, comp_faces)
        elif len(components) != 1:
            hint = ''
            if scan_bounds is not None:
                comp_faces = [
                    scan_boundary_faces(transform_points(comp.vertices, local_to_world), scan_bounds)
                    for comp in components
                ]
                if all(comp_faces) and all(
                    any(f & o for j, o in enumerate(comp_faces) if j != i)
                    for i, f in enumerate(comp_faces)
                ):
                    hint = (
                        ' (all pieces overlap a shared CT scan boundary; if the gap lies outside scan coverage, '
                        f'invoke mark_scan_boundary_clipped(workspace, {organ!r}, reason))'
                    )
            raise ValueError(f'{organ}: completion requires one connected surface, found {len(components)}{hint}')

        require_genus_zero = (organ == 'colon' and require_colon_shape) or is_vessel(organ)
        for comp in components:
            _check_component_quality(organ, comp, require_genus_zero=require_genus_zero)
