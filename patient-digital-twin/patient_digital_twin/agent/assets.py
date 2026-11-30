# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hand patient USD to Blender and merge the edits back, without round-tripping CT.

Every function here needs OpenUSD (the ``usd`` extra). Modules on the package's import
path import this one only when they handle an edited asset.
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Collection
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from ..anatomy import Kind, MeshGeometry
from ..body import HumanBody
from ..export import (
    copy_texture,
    publish_directory,
    vessel_label_volume,
    write_vessel_artifacts,
)
from ..geometry import (
    CenterlineGraph,
    centerline_spacing,
    mesh_centerline,
    transform_points,
    validate_triangles,
)
from ..quality import MIN_ISLAND_FRACTION, repair_mesh
from ..scan_volume import load_artifact
from . import AssetValidationError
from .completion import validate_completion


class CenterlineRegenerationError(AssetValidationError):
    """An edited surface could not produce its required USD centerline."""


def _navigation_vessels(folder, manifest):
    """Vessels of a bundle's navigation arrays, in region-ID order."""
    if manifest is None or 'vessel_mask' not in manifest['artifacts']:
        return []
    if 'vessel_regions' not in manifest['artifacts']:
        raise ValueError('This bundle has no vessel_regions.yaml. '
                         'Export the patient again with this version before editing its vessels.')
    branches = yaml.safe_load((folder / manifest['artifacts']['vessel_regions']).read_text())['branches']
    return [branches[index] for index in sorted(branches)]


def prepare(source: Path, workspace: Path) -> dict:
    """Snapshot a standalone USD or schema-2 bundle; hand only scene content to Blender."""
    source = source.expanduser().resolve()
    if source.is_dir():
        source /= 'patient_twin.yaml'
    manifest = yaml.safe_load(source.read_text()) if source.suffix in {'.yaml', '.yml'} else None
    if manifest is not None and manifest.get('schema_version') != 2:
        raise ValueError('Expected a schema-2 patient bundle')
    usd = source if manifest is None else source.parent / manifest['artifacts']['anatomy_usd']
    stage = Usd.Stage.Open(str(usd))
    if not stage or str(stage.GetDefaultPrim().GetPath()) != '/HumanBody':
        raise ValueError('Expected a pipeline patient USD with default prim /HumanBody')
    if UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError('Expected pipeline Z-up geometry')
    vessel_names = _navigation_vessels(source.parent, manifest)
    workspace.mkdir(parents=True, exist_ok=True)
    stage.Flatten().Export(str(workspace / 'original.usdc'))
    paths = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    if not paths:
        raise ValueError('The asset has no meshes')
    settings = dict(source=str(source), usd=str(usd), manifest=manifest, paths=paths,
                    token=uuid4().hex, vessel_names=vessel_names)
    (workspace / 'edit.json').write_text(json.dumps(settings))
    handoff = Usd.Stage.Open(str(workspace / 'original.usdc'))
    handoff.RemovePrim('/HumanBody/Imaging')
    for path in paths:
        prim = handoff.GetPrimAtPath(path)
        prim.CreateAttribute('userProperties:i4h_path', Sdf.ValueTypeNames.String).Set(path)
    handoff.Export(str(workspace / 'input.usdc'))
    return settings


def load_workspace(workspace: Path) -> dict:
    settings = json.loads((workspace / 'edit.json').read_text())
    settings['vessel_names'] = _navigation_vessels(Path(settings['source']).parent, settings['manifest'])
    return settings


def finalize(workspace: Path, output: Path) -> Path:
    """Merge edits into the original contract and atomically publish a new version."""
    settings = load_workspace(workspace)
    source, manifest = Path(settings['source']), settings['manifest']
    vessel_names = settings['vessel_names']
    original = Usd.Stage.Open(Usd.Stage.Open(str(workspace / 'original.usdc')).Flatten())
    edited = Usd.Stage.Open(str(workspace / 'edited.usdc'))
    if edited:
        edited.Reload()
    if not edited or UsdGeom.GetStageUpAxis(edited) != 'Z':
        raise ValueError('Expected a Z-up Blender USD export')
    meshes = [p for p in edited.Traverse() if p.IsA(UsdGeom.Mesh)]
    paths = []
    for mesh in meshes:
        prim = mesh
        while prim and not prim.GetAttribute('userProperties:i4h_path'):
            prim = prim.GetParent()
        paths.append(str(prim.GetAttribute('userProperties:i4h_path').Get()) if prim else '')
    if len(paths) != len(set(paths)) or set(paths) != set(settings['paths']):
        raise ValueError('Edited USD must contain each original mesh identity exactly once')
    trusted_original = _existing_assets(original)
    changed = [_merge_mesh(original.GetPrimAtPath(path), mesh) for path, mesh in zip(paths, meshes)]
    _merge_materials(original, edited, meshes, paths, settings['token'])

    if settings.get('references') or settings.get('scan_vessels'):
        validate_completion(original, settings, workspace=workspace)

    def write(folder):
        folder.mkdir()
        target = folder / source.name
        if manifest is not None:
            for key, relative in manifest['artifacts'].items():
                if Path(relative).is_absolute() or '..' in Path(relative).parts:
                    raise ValueError(f'Artifact must be inside the bundle: {relative}')
                destination = folder / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if key != 'anatomy_usd':
                    shutil.copy2(source.parent / relative, destination)
            target = folder / manifest['artifacts']['anatomy_usd']
            if 'vessel_mask' in manifest['artifacts'] and any(changed):
                _navigation(original, manifest, folder, vessel_names)
            (folder / 'patient_twin.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
            companion = source.parent / 'human_body.usdc'
            if companion.is_file():
                standalone = Usd.Stage.Open(Usd.Stage.Open(str(companion)).Flatten())
                trusted_standalone = _existing_assets(standalone)
                pairs = [(mesh, path) for mesh, path in zip(meshes, paths) if standalone.GetPrimAtPath(path)]
                for _, path in pairs:
                    _merge_mesh(standalone.GetPrimAtPath(path), original.GetPrimAtPath(path), local=True)
                _merge_materials(standalone, edited, [m for m, _ in pairs], [p for _, p in pairs], settings['token'])
                _copy_textures(standalone, workspace, folder, trusted=trusted_standalone)
                standalone.Export(str(folder / companion.name))
        _copy_textures(original, workspace, target.parent, trusted=trusted_original)
        original.Export(str(target))
        reopened = Usd.Stage.Open(str(target))
        if not reopened or str(reopened.GetDefaultPrim().GetPath()) != '/HumanBody':
            raise ValueError('Final USD failed to reopen')

    result = publish_directory(output, '.edited-patient-', write)
    return result / ('patient_twin.yaml' if manifest is not None else source.name)


def _check_export_repair(prim, points, faces) -> None:
    """Reject an edited mesh that the exporter's mesh repair (``quality.repair``) would change.

    A silent repair would leave the published edit and its UVs
    describing geometry that is not exported, so the agent fixes the mesh instead.
    """
    # Same island exemption as quality.repair.
    grouped = prim.GetCustomDataByKey('anatomy:kind') == Kind.GROUP.value
    _, _, fixes = repair_mesh(points, faces, min_island_fraction=0.0 if grouped else MIN_ISLAND_FRACTION)
    if fixes:
        raise AssetValidationError(
            f'Patient export would repair the edited mesh {prim.GetCustomDataByKey("anatomy:name") or prim.GetPath()}: '
            f'{fixes}. In Blender, merge duplicate vertices and delete zero-area or repeated triangles and loose '
            "pieces with under 1% of the mesh's triangles, then run the scene check again.")


def _merge_mesh(target, edited, *, local=False) -> bool:
    """Keep original geometry exactly when only appearance changed."""
    stage, source = target.GetStage(), edited.GetStage()
    mesh, original = UsdGeom.Mesh(edited), UsdGeom.Mesh(target)
    units = UsdGeom.GetStageMetersPerUnit(stage)
    scale = Gf.Matrix4d().SetScale(UsdGeom.GetStageMetersPerUnit(source) / units)
    cache = UsdGeom.XformCache()
    matrix = scale if local else (cache.GetLocalToWorldTransform(edited) * scale
                                  * cache.GetLocalToWorldTransform(target).GetInverse())
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError('Export triangulated meshes from Blender')
    points, faces = validate_triangles(
        transform_points(mesh.GetPointsAttr().Get(), np.array(matrix).T),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), name=str(target.GetPath()))
    orientation = mesh.GetOrientationAttr().Get()
    if np.linalg.det(np.array(matrix)[:3, :3]) < 0:
        orientation = 'leftHanded' if orientation == 'rightHanded' else 'rightHanded'
    old_points = np.asarray(original.GetPointsAttr().Get())
    geometry_changed = (points.shape != old_points.shape
                        or not np.allclose(points * units, old_points * units, rtol=0, atol=1e-5)
                        or not np.array_equal(faces.ravel(), original.GetFaceVertexIndicesAttr().Get())
                        or orientation != original.GetOrientationAttr().Get())
    # Replace appearance properties; leave identity, transforms and unrelated metadata intact.
    names = {p.GetName() for prim in (target, edited) for p in prim.GetAuthoredProperties()
             if p.GetName().startswith(('primvars:', 'material:binding'))}
    if geometry_changed:
        if not local:
            _check_export_repair(target, points, faces)
        names.update(set(UsdGeom.Mesh.GetSchemaAttributeNames()) - {'xformOpOrder', 'visibility', 'purpose'})
        points = points.astype(np.float32)
        if target.HasAttribute('centerline:points'):
            try:
                old_graph = np.asarray(target.GetAttribute('centerline:points').Get())
                edges = np.asarray(target.GetAttribute('centerline:edges').Get())
                spacing_m = centerline_spacing(old_graph, edges) * units
                graph = mesh_centerline(points.astype(float) * units, faces, spacing_m)
            except ValueError as exc:
                raise CenterlineRegenerationError(
                    f'Cannot regenerate the USD centerline for {target.GetPath()}. {exc}'
                ) from exc
            target.GetAttribute('centerline:points').Set(Vt.Vec3fArray.FromNumpy((graph.points / units).astype(np.float32)))
            target.GetAttribute('centerline:edges').Set(Vt.Vec2iArray.FromNumpy(graph.edges.astype(np.int32)))
            target.GetAttribute('centerline:radii').Set(Vt.FloatArray.FromNumpy((graph.radii / units).astype(np.float32)))
    for name in names:
        target.RemoveProperty(name)
        prop = edited.GetProperty(name)
        if prop and prop.IsAuthored():
            Sdf.CopySpec(source.GetRootLayer(), prop.GetPath(), stage.GetRootLayer(), target.GetPath().AppendProperty(name))
        attr = target.GetAttribute(name)
        if attr and attr.GetTypeName() == Sdf.ValueTypeNames.Normal3fArray and attr.Get():
            normals = np.asarray(attr.Get(), dtype=np.float64) @ np.linalg.inv(np.array(matrix, dtype=np.float64)[:3, :3]).T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
            attr.Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    if geometry_changed:
        original.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        original.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(original.GetPointsAttr().Get()))
        original.CreateOrientationAttr(orientation)
    for child in target.GetChildren():
        if child.IsA(UsdGeom.Subset):
            stage.RemovePrim(child.GetPath())
    for child in edited.GetChildren():
        if child.IsA(UsdGeom.Subset):
            Sdf.CopySpec(source.GetRootLayer(), child.GetPath(), stage.GetRootLayer(), target.GetPath().AppendChild(child.GetName()))
    return geometry_changed


def _merge_materials(original, edited, meshes, paths, token):
    """Copy shader networks and remap their connections and mesh/subset bindings."""
    materials = [p for p in edited.Traverse() if p.IsA(UsdShade.Material)]
    root = '/HumanBody/Looks/Edited_' + token
    UsdGeom.Scope.Define(original, root)
    remap = {p.GetPath(): Sdf.Path(root + '/Material_' + str(i)) for i, p in enumerate(materials)}
    for material in materials:
        Sdf.CopySpec(edited.GetRootLayer(), material.GetPath(), original.GetRootLayer(), remap[material.GetPath()])
    remap.update({p.GetPath(): Sdf.Path(path) for p, path in zip(meshes, paths)})

    def retarget(targets):
        for before, after in remap.items():
            targets = [p.ReplacePrefix(before, after) if p.HasPrefix(before) else p for p in targets]
        return targets

    for root_path in remap.values():
        for prim in Usd.PrimRange(original.GetPrimAtPath(root_path)):
            for prop in prim.GetProperties():
                if isinstance(prop, Usd.Relationship):
                    prop.SetTargets(retarget(prop.GetTargets()))
                elif connections := retarget(prop.GetConnections()):
                    prop.SetConnections(connections)


_TEXTURE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff', '.bmp'}


def _existing_assets(stage) -> set[tuple[str, str, str]]:
    """Record asset attributes already present on a trusted stage before merging edits."""
    existing: set[tuple[str, str, str]] = set()
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset and (asset := attr.Get()) and asset.path:
                existing.add((str(prim.GetPath()), attr.GetName(), asset.resolvedPath or asset.path))
    return existing


def _copy_textures(stage, workspace, destination, *, trusted: Collection[tuple[str, str, str]] = ()):
    """Package validated workspace texture images with relative paths beside the final USD."""
    from PIL import Image

    root = Path(workspace).resolve()
    dest = Path(destination).resolve()
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            asset = attr.Get()
            if not asset or not asset.path:
                continue
            key = (str(prim.GetPath()), attr.GetName(), asset.resolvedPath or asset.path)
            if key in trusted:
                source_path = Path(asset.resolvedPath or asset.path)
                if not source_path.is_absolute():
                    source_path = dest / source_path
                if not source_path.is_file():
                    raise ValueError(f'Unresolved texture: {asset.path}')
                attr.Set(Sdf.AssetPath(copy_texture(source_path, dest)))
                continue
            raw = Path(asset.path)
            resolved = (raw if raw.is_absolute() else root / raw).resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f'Texture path escapes workspace: {asset.path}')
            if not resolved.is_file():
                raise ValueError(f'Unresolved texture: {asset.path}')
            if resolved.suffix.lower() not in _TEXTURE_SUFFIXES:
                raise ValueError(f'Unsupported texture file type: {asset.path}')
            try:
                with Image.open(resolved) as image:
                    image.verify()
            except Exception as exc:
                raise ValueError(f'Invalid texture image {asset.path}: {exc}') from exc
            attr.Set(Sdf.AssetPath(copy_texture(resolved, dest)))


def _navigation(stage, manifest, folder, names):
    """Regenerate every vessel file from the edited meshes with the bundle exporter's own code."""
    artifacts = manifest['artifacts']
    scan = load_artifact(folder / artifacts['volume_metadata'])
    quality = manifest.get('quality')
    if quality is None:
        gap = None  # Exported with repair_body=False, so without gap bridging.
    elif 'centerline_max_gap_m' in quality:
        gap = quality['centerline_max_gap_m']
    else:
        raise ValueError('This bundle does not record the vessel gap distance of its export. '
                         'Export the patient again with this version before editing its vessels.')
    to_index = np.linalg.inv(scan.ijk_to_world)
    cache = UsdGeom.XformCache()
    meshes = []
    for name in names:
        prim = stage.GetPrimAtPath(manifest['anatomy']['structures'][name]['prim_path'])
        if UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            raise ValueError(f'Navigation vessel is hidden: {name}')
        mesh = UsdGeom.Mesh(prim)
        world = transform_points(mesh.GetPointsAttr().Get(), np.array(cache.GetLocalToWorldTransform(prim)).T)
        meshes.append((name, transform_points(world, to_index),
                       np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)))
    paths, report = write_vessel_artifacts(scan, folder, vessel_label_volume(scan, meshes), names, gap)
    artifacts.update(paths)
    if quality is not None:
        for key in ('centerline_bridges', 'centerline_components'):
            quality.pop(key, None)
        quality.update(report)


def read_edited_geometry(body: HumanBody, edited: Path) -> Usd.Stage:
    """Replace changed meshes in ``body`` with the edited ones, keeping patient transforms.

    Winding is normalized in memory only: the published or user-supplied file is never
    rewritten. Returns that normalized stage for ``restore_appearance``.
    """
    stage = Usd.Stage.Open(str(edited))
    units = UsdGeom.GetStageMetersPerUnit(stage)
    for prim in stage.Traverse():
        name = prim.GetCustomDataByKey('anatomy:name')
        if not prim.IsA(UsdGeom.Mesh) or name not in body.anatomy.structures:
            continue
        structure = body.anatomy.structures[name]
        mesh = UsdGeom.Mesh(prim)
        _normalize_winding(mesh)
        points, faces = validate_triangles(np.asarray(mesh.GetPointsAttr().Get(), dtype=float) * units,
                                           np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3))
        previous = np.asarray(structure.mesh.vertices)
        if (points.shape == previous.shape and np.allclose(points, previous, rtol=0, atol=1e-5)
                and np.array_equal(faces, np.asarray(structure.mesh.faces))):
            continue
        structure.mesh, structure.centerline = MeshGeometry(points, faces), None
        if prim.HasAttribute('centerline:points'):
            structure.centerline = CenterlineGraph(
                points=np.asarray(prim.GetAttribute('centerline:points').Get(), dtype=float) * units,
                edges=np.asarray(prim.GetAttribute('centerline:edges').Get(), dtype=np.int64),
                radii=np.asarray(prim.GetAttribute('centerline:radii').Get(), dtype=float) * units,
            )
    return stage


def _normalize_winding(mesh: UsdGeom.Mesh) -> None:
    """Make a reflected (left-handed) edit right-handed, reordering its per-corner data."""
    if mesh.GetOrientationAttr().Get() != UsdGeom.Tokens.leftHanded:
        return
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    mesh.GetFaceVertexIndicesAttr().Set(faces[:, ::-1].ravel().tolist())
    order = np.arange(faces.size).reshape(-1, 3)[:, ::-1].ravel()
    for variable in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
        if variable.GetInterpolation() == UsdGeom.Tokens.faceVarying:
            values = variable.ComputeFlattened()
            variable.Set([values[int(index)] for index in order])
            variable.BlockIndices()
    if mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
        normals = mesh.GetNormalsAttr().Get()
        mesh.GetNormalsAttr().Set([normals[int(index)] for index in order])
    mesh.GetOrientationAttr().Set(UsdGeom.Tokens.rightHanded)


def restore_appearance(target: Path, edited: Usd.Stage, textured: set[str]) -> None:
    """Carry the edit's materials and UVs onto final geometry, except for retextured structures.

    ``edited`` is the stage returned by ``read_edited_geometry``, whose per-corner data
    matches the normalized winding.
    """
    stage = Usd.Stage.Open(str(target))
    trusted = _existing_assets(stage)
    meshes = [prim for prim in edited.Traverse() if prim.IsA(UsdGeom.Mesh)
              and prim.GetCustomDataByKey('anatomy:name') not in textured
              and stage.GetPrimAtPath(prim.GetPath())]
    for mesh in meshes:
        destination = stage.GetPrimAtPath(mesh.GetPath())
        if not np.array_equal(UsdGeom.Mesh(destination).GetFaceVertexIndicesAttr().Get(),
                              UsdGeom.Mesh(mesh).GetFaceVertexIndicesAttr().Get()):
            raise ValueError(f'{mesh.GetPath()}: exported triangles differ from the edit, so its UVs cannot be restored')
        for prop in mesh.GetAuthoredProperties():
            if prop.GetName().startswith(('primvars:', 'material:binding')) or prop.GetName() == 'normals':
                Sdf.CopySpec(edited.GetRootLayer(), prop.GetPath(), stage.GetRootLayer(),
                             destination.GetPath().AppendProperty(prop.GetName()))
        for child in mesh.GetChildren():
            if child.IsA(UsdGeom.Subset):
                Sdf.CopySpec(edited.GetRootLayer(), child.GetPath(), stage.GetRootLayer(), child.GetPath())
    _merge_materials(stage, edited, meshes, [str(mesh.GetPath()) for mesh in meshes], 'refinement')
    _copy_textures(stage, Path(edited.GetRootLayer().realPath).parent, target.parent, trusted=trusted)
    stage.GetRootLayer().Save()
