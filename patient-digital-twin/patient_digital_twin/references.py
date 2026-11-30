# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Anatomy reference models (packaged catalog IDs or local GLB paths) for agent edits."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from ._reference_assets import materialize
from .anatomy import is_vessel

CATALOG = Path(__file__).resolve().parent / 'data' / 'anatomy' / 'catalog.json'


def parse_references(items, option='--anatomy-reference') -> dict[str, str]:
    """Parse repeated ``ORGAN=REFERENCE`` command-line values."""
    result: dict[str, str] = {}
    for item in items:
        organ, separator, reference = item.partition('=')
        if not separator or not organ or not reference or organ in result:
            raise ValueError(f'{option} requires unique ORGAN=REFERENCE entries')
        result[organ] = reference
    return result


def load_catalog(path: str | Path = CATALOG) -> dict[str, dict]:
    """Read the flat reference catalog mapping reference IDs to download/node definitions."""
    catalog = json.loads(Path(path).expanduser().read_text(encoding='utf-8'))
    if not isinstance(catalog, dict) or not catalog or not all(isinstance(v, dict) for v in catalog.values()):
        raise ValueError(f'Unsupported anatomy reference catalog: {path}')
    return catalog


def resolve_references(references: Mapping[str, str | Path], include_major_branches: bool = False) -> dict[str, dict]:
    """Validate reference IDs, local GLB paths, and node selections without downloading."""
    if include_major_branches and not any(is_vessel(name) for name in references):
        raise ValueError('--major-branching requires a vessel reference')
    catalog = load_catalog()
    resolved: dict[str, dict] = {}
    for organ, spec in references.items():
        text = str(spec)
        if text.lower().endswith('.glb'):
            model = Path(text).expanduser().resolve()
            if not model.is_file():
                raise FileNotFoundError(f'Reference GLB not found: {model}')
            if is_vessel(organ) and include_major_branches:
                raise ValueError(f'Local GLB reference has no named major branches for {organ}')
            resolved[organ] = dict(id=model.stem, entry=None, model=model, nodes=None, branches=[], description='')
            continue
        if text not in catalog:
            raise ValueError(f'Unknown anatomy reference {text!r}. Available: {", ".join(sorted(catalog))}')
        entry = catalog[text]
        nodes = entry.get('nodes', {}).get(organ, [])
        if not nodes:
            raise ValueError(f'Reference {text!r} has no node selection for {organ}')
        branches: list[str] = []
        if is_vessel(organ) and include_major_branches:
            branches = entry.get('major_branches', {}).get(organ, [])
            if not branches:
                raise ValueError(f'This reference has no named major branches for {organ}')
        resolved[organ] = dict(id=text, entry=entry, model=None, nodes=list(dict.fromkeys([*nodes, *branches])),
                               branches=branches, description=entry.get('description', ''))
    return resolved


def load_references(references: Mapping[str, str | Path], include_major_branches: bool = False, *,
                    cache: Path | None = None) -> dict[str, dict]:
    """Resolve references and materialize a local GLB path for each one."""
    loaded = resolve_references(references, include_major_branches)
    for item in loaded.values():
        if item['model'] is None:
            item['model'] = materialize(item['entry'], cache)
    return loaded
