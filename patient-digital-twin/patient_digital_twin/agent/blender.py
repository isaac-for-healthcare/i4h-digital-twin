# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small scene handoff, executed inside Blender through upstream Blender MCP.

Blender modules are imported inside each function: other code imports this module
only to locate the file it sends to Blender or to share pure-NumPy boundary checks.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

# Margin (in CT voxels) within which a mesh surface counts as overlapping a CT scan boundary face.
SCAN_BOUNDARY_VOXELS = 3.0
SCAN_BOUNDARY_EXITS_FILE = 'scan_boundary_exits.json'

USD_IMPORT_OPTIONS = dict(import_visible_only=False, property_import_mode='ALL', merge_parent_xform=False)
USD_EXPORT_OPTIONS = dict(export_animation=False, export_materials=True, generate_preview_surface=True,
                          export_custom_properties=True, triangulate_meshes=True, export_lights=False,
                          export_cameras=False, export_hair=False, export_armatures=False,
                          export_shapekeys=False, relative_paths=True, overwrite_textures=True)


def _check_usd_support():
    import bpy

    for operator, options in ((bpy.ops.wm.usd_import, USD_IMPORT_OPTIONS), (bpy.ops.wm.usd_export, USD_EXPORT_OPTIONS)):
        try:
            properties = operator.get_rna_type().properties.keys()
        except KeyError:
            # Blender built without USD (e.g. Ubuntu's blender package) has no USD operators at all.
            raise RuntimeError(f'Blender {bpy.app.version_string} was built without USD import/export, which agent '
                               'editing needs; set BLENDER_EXECUTABLE to a Blender with USD support') from None
        missing = options.keys() - properties
        if missing:
            raise RuntimeError(f'Blender {bpy.app.version_string} lacks required USD options: {sorted(missing)}')


def open_asset(directory):
    import bpy
    from mathutils import Matrix

    _check_usd_support()
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = bpy.data.scenes.new('I4H ' + settings['token'])
    # Use the same lightweight engine in patient and reference scenes. Offscreen
    # inspection should not switch between Eevee and Workbench render contexts.
    scene.render.engine = 'BLENDER_WORKBENCH'
    bpy.context.window.scene = scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    bpy.ops.wm.usd_import(filepath=str(folder / 'input.usdc'), **USD_IMPORT_OPTIONS)
    # Bake import unit/parent transforms so mesh editing coordinates are meters.
    for obj in scene.objects:
        if obj.type == 'MESH':
            obj.data.transform(obj.matrix_world)
            obj.parent = None
            obj.matrix_world = Matrix.Identity(4)
    scene['i4h_session'] = settings['token']
    for organ, reference in settings.get('references', {}).items():
        reference_scene = bpy.data.scenes.new('I4H Reference ' + organ + ' ' + settings['token'])
        reference_scene.render.engine = 'BLENDER_WORKBENCH'
        bpy.context.window.scene = reference_scene
        reference_scene.unit_settings.system = 'METRIC'
        reference_scene.unit_settings.scale_length = 1.0
        bpy.ops.import_scene.gltf(filepath=reference['file'])
        keep = []
        selected = reference.get('nodes')
        for obj in reference_scene.objects:
            name, dot, suffix = obj.name.rpartition('.')
            original_name = name if dot and suffix.isdigit() else obj.name
            if obj.type == 'MESH' and (selected is None or original_name in selected):
                obj.data.transform(obj.matrix_world)
                obj.parent = None
                obj.matrix_world = Matrix.Identity(4)
                keep.append(obj)
        if not keep:
            raise ValueError('No selected reference geometry for ' + organ)
        for obj in list(reference_scene.objects):
            if obj not in keep:
                bpy.data.objects.remove(obj, do_unlink=True)
        # Import builds an evaluated view layer containing the entire reference.
        # Flush removed IDs while this scene is active: leaving its stale graph
        # behind can later dereference a deleted object's runtime during capture.
        bpy.context.view_layer.update()
        reference_scene['i4h_reference'] = organ
    bpy.context.window.scene = scene
    bpy.context.view_layer.update()
    (folder / 'opened').touch()


def open_checkpoint(directory):
    import bpy

    _check_usd_support()
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    with bpy.data.libraries.load(str(folder / 'edited.blend'), link=False) as (source, loaded):
        target = settings.get('checkpoint_scene', 'I4H ' + settings['token'])
        references = [name for name in source.scenes
                      if name.startswith('I4H Reference ') and settings['token'] in name]
        loaded.scenes = [target, *references]
    scene = loaded.scenes[0]
    if scene is None or scene.get('i4h_session') != settings['token']:
        raise ValueError('The Blender checkpoint does not contain this editing session')
    bpy.context.window.scene = scene
    (folder / 'opened').touch()


def _editing_scene(settings):
    """Make this session's I4H scene active in every window and return it.

    An agent may stop while a reference scene is active; checks and saves must not depend on that.
    """
    import bpy

    scene = next((s for s in bpy.data.scenes if s.get('i4h_session') == settings['token']), None)
    if scene is None:
        raise ValueError('The I4H editing scene was deleted')
    for window in bpy.context.window_manager.windows:
        window.scene = scene
    return scene


def _face_components(vertices: Any, triangles: Any) -> list[Any]:
    """Split welded triangles across manifold (2-face) edges, matching ``trimesh.split``."""
    from collections import defaultdict, deque

    import numpy as np

    if not len(triangles):
        return []
    _, inverse = np.unique(vertices, axis=0, return_inverse=True)
    faces = inverse[triangles]
    edge_to_faces = defaultdict(list)
    for face_idx, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                edge_to_faces[(min(u, v), max(u, v))].append(face_idx)
    neighbors: list[list[int]] = [[] for _ in range(len(faces))]
    for shared in edge_to_faces.values():
        if len(shared) == 2:
            f0, f1 = shared
            neighbors[f0].append(f1)
            neighbors[f1].append(f0)
    seen = [False] * len(faces)
    components = []
    for start in range(len(faces)):
        if seen[start]:
            continue
        seen[start] = True
        queue = deque([start])
        group = []
        while queue:
            cur = queue.popleft()
            group.append(cur)
            for nxt in neighbors[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    queue.append(nxt)
        components.append(vertices[np.unique(triangles[group])])
    return components


def scan_boundary_faces(points, scan_bounds, *, in_blender_m: bool = False) -> set[str]:
    """Return the CT boundary faces (``i_lo``, ``i_hi``, ...) overlapped by ``points``."""
    import numpy as np

    pts = np.asarray(points, dtype=float)
    if not len(pts):
        return set()
    shape = np.asarray(scan_bounds['shape'], dtype=float)
    key = 'array_index_to_blender_m' if in_blender_m else 'array_index_to_scan'
    inv_to_space = np.linalg.inv(np.asarray(scan_bounds[key], dtype=float))
    tol = float(scan_bounds.get('tolerance_voxels', SCAN_BOUNDARY_VOXELS))
    idx = pts @ inv_to_space[:3, :3].T + inv_to_space[:3, 3]
    faces: set[str] = set()
    for axis, name in enumerate(('i', 'j', 'k')):
        other = [a for a in range(3) if a != axis]
        within_footprint = np.all((idx[:, other] >= -tol) & (idx[:, other] <= (shape[other] - 1.0) + tol), axis=1)
        if not np.any(within_footprint):
            continue
        coord = idx[within_footprint, axis]
        if np.any((coord >= -tol) & (coord <= tol)):
            faces.add(f'{name}_lo')
        hi = shape[axis] - 1.0
        if np.any((coord >= hi - tol) & (coord <= hi + tol)):
            faces.add(f'{name}_hi')
    return faces


def validate_boundary_exit(organ: str, reason: str, component_faces: list[set[str]]) -> list[str]:
    """Verify a requested scan-boundary exit is backed by genuine CT boundary overlap; return touched faces."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f'{organ}: scan-boundary exit requires a concise non-empty reason')
    if not component_faces:
        raise ValueError(f'{organ}: mesh has no vertices')
    if len(component_faces) == 1:
        if not component_faces[0]:
            raise ValueError(
                f'{organ}: scan-boundary exit is only allowed when the anatomy overlaps a CT scan boundary; '
                'this surface lies completely inside the scan volume'
            )
    else:
        if not all(component_faces):
            interior = [i for i, faces in enumerate(component_faces) if not faces]
            raise ValueError(
                f'{organ}: scan-boundary exit is only allowed when every component overlaps a CT scan boundary; '
                f'interior component(s) {interior} must be bridged or removed'
            )
        # A scan-boundary split leaves and re-enters the same face; opposite faces indicate an interior break.
        for i, faces in enumerate(component_faces):
            if not any(faces & other for j, other in enumerate(component_faces) if j != i):
                raise ValueError(
                    f'{organ}: scan-boundary exit rejected because component {i} (faces {sorted(faces)}) '
                    'does not share a CT scan boundary face with any other component; bridge the interior break'
                )
    return sorted(set().union(*component_faces))


def _component_boundary_faces(obj, scan_bounds):
    """Return touched CT scan boundary faces for each face-connected component of Blender mesh ``obj``."""
    import bpy
    import numpy as np

    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        n_verts, n_tris = len(mesh.vertices), len(mesh.loop_triangles)
        if not n_verts or not n_tris:
            return []
        coords = np.empty(n_verts * 3, dtype=float)
        mesh.vertices.foreach_get('co', coords)
        triangles = np.empty(n_tris * 3, dtype=int)
        mesh.loop_triangles.foreach_get('vertices', triangles)
    finally:
        evaluated.to_mesh_clear()
    local_to_world = np.array(obj.matrix_world, dtype=float)
    return [
        scan_boundary_faces(
            comp @ local_to_world[:3, :3].T + local_to_world[:3, 3],
            scan_bounds,
            in_blender_m=True,
        )
        for comp in _face_components(coords.reshape(-1, 3), triangles.reshape(-1, 3))
    ]


def _verify_boundary_exit_in_scene(scene, settings, organ, reason):
    """Verify ``organ`` genuinely overlaps a CT scan boundary before recording an exit."""
    targets = {name: rec['target'] for name, rec in settings.get('references', {}).items()}
    targets.update(settings.get('scan_vessels', {}))
    if organ not in targets:
        raise ValueError(f'Scan-boundary exit target is not an active completion target: {organ}')
    if not settings.get('completion', {}).get('require_connected', True):
        raise ValueError(f'{organ}: scan-boundary exit applies only to completion/repair tasks')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f'{organ}: scan-boundary exit requires a concise non-empty reason')
    scan_bounds = settings.get('scan_bounds')
    if not scan_bounds:
        raise ValueError(f'{organ}: scan-boundary exit requires CT scan bounds in the asset')
    target_path = targets[organ]
    obj = next((o for o in scene.objects if o.type == 'MESH' and o.data.get('i4h_path') == target_path), None)
    if obj is None:
        raise ValueError(f'{organ}: mesh {target_path} not found in editing scene')
    return validate_boundary_exit(organ, reason, _component_boundary_faces(obj, scan_bounds))


def mark_scan_boundary_clipped(directory, organ, reason):
    """Invoke the scan-boundary exit option for ``organ`` if and only if it overlaps a CT scan boundary."""
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = _editing_scene(settings)
    faces = _verify_boundary_exit_in_scene(scene, settings, organ, reason)
    path = folder / SCAN_BOUNDARY_EXITS_FILE
    exits = json.loads(path.read_text()) if path.is_file() else {}
    exits[organ] = {'reason': reason.strip(), 'faces': faces}
    tmp = folder / f'.{SCAN_BOUNDARY_EXITS_FILE}'
    tmp.write_text(json.dumps(exits, indent=2) + '\n')
    tmp.replace(path)
    return exits[organ]


def check_asset(directory):
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = _editing_scene(settings)
    meshes = [o for o in scene.objects if o.type == 'MESH']
    paths = [o.data.get('i4h_path') for o in meshes]
    if len(paths) != len(set(paths)) or set(paths) != set(settings['paths']):
        raise ValueError('Keep the existing meshes and their i4h_path identity; add/delete/split/join is unsupported')
    if any(o.mode != 'OBJECT' for o in meshes):
        raise ValueError('Leave Edit Mode before exporting')
    if any(o.type not in {'MESH', 'EMPTY', 'LIGHT', 'CAMERA'} for o in scene.objects):
        raise ValueError('Only mesh edits, materials and textures are supported')
    exits_path = folder / SCAN_BOUNDARY_EXITS_FILE
    if exits_path.is_file():
        for organ, entry in json.loads(exits_path.read_text()).items():
            reason = entry.get('reason', '') if isinstance(entry, dict) else str(entry)
            _verify_boundary_exit_in_scene(scene, settings, organ, reason)
    return meshes


def export_asset(directory):
    import bpy

    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = _editing_scene(settings)
    # Preserve the agent result before export/validation so failed runs can be recovered.
    checkpoint = folder / '.edited.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(checkpoint), copy=True)
    checkpoint.replace(folder / 'edited.blend')
    settings['checkpoint_scene'] = scene.name
    metadata = folder / '.edit.json'
    metadata.write_text(json.dumps(settings))
    metadata.replace(folder / 'edit.json')
    meshes = check_asset(directory)
    for obj in meshes:
        obj['i4h_path'] = obj.data['i4h_path']
    with _export_all_meshes(scene):
        bpy.ops.wm.usd_export(filepath=str(folder / 'edited.usdc'), **USD_EXPORT_OPTIONS)


@contextlib.contextmanager
def _export_all_meshes(scene):
    """Reveal all meshes temporarily so USD export includes hidden geometry."""
    import bpy

    saved, hidden = [], []

    def reveal(owner, attribute):
        saved.append((owner, attribute, getattr(owner, attribute)))
        setattr(owner, attribute, False)

    try:
        layers = [bpy.context.view_layer.layer_collection]
        while layers:
            layer = layers.pop()
            layers.extend(layer.children)
            reveal(layer, 'exclude')
            reveal(layer, 'hide_viewport')
            reveal(layer.collection, 'hide_viewport')
            reveal(layer.collection, 'hide_render')
        for obj in scene.objects:
            hidden.append((obj, obj.hide_get()))
            obj.hide_set(False)
            reveal(obj, 'hide_viewport')
            reveal(obj, 'hide_render')
        bpy.context.view_layer.update()
        yield
    finally:
        for obj, value in hidden:
            obj.hide_set(value)
        for owner, attribute, value in reversed(saved):
            setattr(owner, attribute, value)
