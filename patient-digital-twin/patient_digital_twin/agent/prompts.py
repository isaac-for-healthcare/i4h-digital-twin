# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Instructions sent to the editing agent; CLI and Python callers share them."""
from __future__ import annotations

import json
from pathlib import Path

from ..anatomy import is_vessel
from ..quality import DEFAULT_MAX_GAP_M

AORTA_MAJOR_BRANCHES = (
    'brachiocephalic_artery', 'left_common_carotid_artery', 'left_subclavian_artery',
    'celiac_trunk', 'superior_mesenteric_artery', 'inferior_mesenteric_artery',
    'left_renal_artery', 'right_renal_artery', 'left_common_iliac_artery', 'right_common_iliac_artery',
)

COLON_REPAIR = (
    'For colon, work in order: (1) fix overall course, caliber, and topology (collapsed spans, narrow bridges, '
    'internal holes/handles, and accidental fusions or shortcuts between neighboring loops — do not skip a '
    'single-piece colon if it still has holes/handles, stair-stepping, or malformed blobs); (2) remove scan '
    'stair-stepping; (3) preserve or restore regional haustra without smoothing into a featureless tube or '
    'bridging wide gaps with a thin noodle. Match surrounding bowel caliber across every bridge. '
    'Produce a closed, manifold, consistently oriented, genus-zero surface (Euler characteristic 2 with capped ends); '
    'do not add appendix or small intestine from the reference.'
)

SCAN_BOUNDARY_EXIT = (
    'Scan-boundary exit option: if and only if a target genuinely overlaps a CT scan boundary face (for example, '
    'an aorta whose arch lies outside an abdomen-only CT, or a colon loop that exits and re-enters the same scan '
    'boundary face), call mark_scan_boundary_clipped(workspace, "<organ>", "<reason>") after removing any '
    'non-boundary fragments and making every surviving piece closed, manifold, and genus-zero. '
    'Never invoke it for interior breaks or organs that do not touch the scan edge, and never ask the user '
    'interactive questions.'
)

TASKS = {
    'complete': (
        'Complete missing sections of the selected anatomy using the supplied reference (or CT for vessels). '
        'Follow the patient-supported course and scale; bridge gaps only when surviving geometry and evidence '
        'support the connection. Do not replace the patient with the reference or extend past scan coverage.'
    ),
    'repair': (
        'Repair demonstrated mesh defects (bad connections, holes, collapsed spans, non-manifold edges, winding, '
        'or self-intersections) in the selected anatomy using the smallest edit that fixes each defect. '
        'Preserve meaningful branches, folds, and patient placement.'
    ),
    'refine': (
        'Smooth scan stair-stepping and localized noise on the selected anatomy without changing connectivity, '
        'course, caliber, volume, or real anatomical folds such as colon haustra. Preserve existing UVs and materials.'
    ),
    'texture': (
        'Correct materials, UV mapping, and texture appearance on the selected anatomy without moving vertices, '
        'changing topology, or altering placement. Match the visible tissue surface (e.g. serosa vs mucosa), '
        'avoid baked lighting or conspicuous tiling, and keep export-compatible image textures and Principled BSDF materials.'
    ),
}

COMMON = (
    'Edit only the named targets; leave other anatomy, CT registration, units, object identities, and placement intact. '
    'Start with one overview check and batched measurements, apply bounded edits early, and batch related Python calls. '
    'Do not skip a single-piece target if it still has holes/tunnels, non-manifold seams, or blocky cut ends. '
    'Before finishing, leave Object Mode active, run check_asset, fix any reported errors, and summarize your changes.'
)


def validate_task_scope(task: str | None, targets=(), custom: str = '', *, references=(),
                        major_branching: bool = False) -> tuple[str, ...]:
    """Validate task, target, and reference combinations; return canonical ordered target names."""
    if task is None:
        if not custom.strip():
            raise ValueError('Choose --agent-task or provide --agent-prompt')
        if major_branching:
            raise ValueError('--major-branching applies only to complete or repair')
        return tuple(dict.fromkeys(targets or references))
    if task not in TASKS:
        raise ValueError(f'Unknown agent task: {task}')
    names = tuple(dict.fromkeys(targets or references))
    if not names:
        raise ValueError('Named tasks require --agent-target or --anatomy-reference targets')
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError('Agent targets must be nonempty structure names')
    if task in {'complete', 'repair'} and (missing := [n for n in names if n not in references and not is_vessel(n)]):
        raise ValueError(f'Completion and repair need an anatomy reference for every target except vessels, '
                         f'which follow the patient CT: {", ".join(missing)}')
    if set(references) - set(names):
        raise ValueError('Anatomy references must belong to the selected agent targets')
    if major_branching and task not in {'complete', 'repair'}:
        raise ValueError('--major-branching applies only to complete or repair')
    return names


def build_prompt(task: str | None, targets=(), custom: str = '', *, references=(),
                 major_branching: bool = False) -> str:
    """Build explicit scope and operation instructions without interpreting free text."""
    names = validate_task_scope(task, targets, custom, references=references, major_branching=major_branching)
    if task is None:
        return custom
    return (f'Operation: {task}.\nTargets: {", ".join(names)}.\n'
            + TASKS[task] + '\n\n' + COMMON
            + ('\nAdditional user instructions:\n' + custom if custom.strip() else ''))


def reference_prompt(records: dict, operation: str | None, include_major_branches: bool) -> str:
    """Instructions for read-only reference scenes prepared in Blender."""
    summary = {
        name: {'scene': f'I4H Reference {name}', 'nodes': rec['nodes'], 'major_branches': rec['branches'],
               'description': rec.get('description', '')}
        for name, rec in records.items()
    }
    if operation in {'refine', 'texture'}:
        return (f'\nRead-only reference scenes: {json.dumps(summary)}.\n'
                f'Use them only for the requested {operation} operation; do not copy reference geometry.')
    notes = []
    if 'colon' in records:
        notes.append(COLON_REPAIR)
    vessels = [name for name in records if is_vessel(name)]
    if vessels:
        branch_note = ('Include only the selected major branch junctions (including tributaries for veins).'
                       if include_major_branches
                       else 'Preserve existing supported branches without adding new ones.')
        vessel_note = (
            f'For vessels ({", ".join(vessels)}): correct course, caliber, and branch topology before smoothing; '
            'keep arteries and veins separate, keep separately labeled vessels as separate objects, and do not '
            'impose unbranched colon topology on vessel trees. '
            f'Export bridges navigation-centerline gaps up to {DEFAULT_MAX_GAP_M * 1000:g} mm within one circulation, '
            f'so close a mesh gap only when anatomy and the reference support it. {branch_note}'
        )
        if 'aorta' in vessels:
            aorta_note = (
                'include selected major branch junctions (' + ', '.join(AORTA_MAJOR_BRANCHES) + ')'
                if include_major_branches
                else 'keep the main aortic course only; remove side branches without shortening the main course'
            )
            vessel_note += f' For aorta: {aorta_note}.'
        notes.append(vessel_note)
    suffix = ('\n' + '\n'.join(notes)) if notes else ''
    return (f'\nRead-only reference scenes (named "I4H Reference <organ> <session token>"): {json.dumps(summary)}.\n'
            'Use references as shape/topology guidance only; do not copy reference meshes into the patient. '
            'Each completed target must end as one closed, manifold, consistently oriented surface without holes or '
            'non-manifold seams (unless scan-boundary clipped).\n'
            + SCAN_BOUNDARY_EXIT + suffix)


def scan_vessel_prompt(vessels, ct: str, ct_info: str) -> str:
    """Instructions for completing vessels from the patient CT when no anatomy reference is given."""
    return (f'\nFor {", ".join(vessels)}, use the patient CT as evidence. Load {ct!r} with '
            f'numpy.load({ct!r}, mmap_mode="r"); {ct_info!r} maps array indices (in array_axes order) to Blender '
            'scene meters via array_index_to_blender_m. Follow the vessel lumen in the CT between facing pieces and '
            'join them with matching caliber (avoid pinched thin bridges or stepped seams; weld cleanly and smooth '
            'the junction so the result is closed, manifold, and genus-zero with no internal tunnels) without '
            'crossing into other vessels, bone, or air. Each target must end as one connected surface (unless '
            'scan-boundary clipped).\n' + SCAN_BOUNDARY_EXIT)


def session_prompt(task: str, settings: dict, workspace: Path, worker: Path) -> str:
    """Wrap the task with this session's scene and its check command."""
    return (f"Edit the active I4H scene (session {settings['token']}).\n{task}\n"
            f"Scene helpers: exec(compile(open({str(worker)!r}).read(), {str(worker)!r}, 'exec')); "
            f"check_asset({str(workspace)!r})  # also defines mark_scan_boundary_clipped({str(workspace)!r}, organ, reason)")
