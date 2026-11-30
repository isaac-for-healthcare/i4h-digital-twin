# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent editing options; importing this package starts no session and needs no SDK."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..references import resolve_references
from .prompts import validate_task_scope

ALLOW_BLENDER_CODE_ENV = 'I4H_ALLOW_BLENDER_CODE'
BACKENDS = ('codex', 'claude')
# Codex sessions use these unless a model or effort is given; Claude uses its SDK defaults.
DEFAULT_CODEX_MODEL = 'gpt-6.2-astra'
DEFAULT_CODEX_EFFORT = 'low'
# Reasoning effort levels each SDK accepts; a model may support fewer.
EFFORTS = {'codex': ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'),
           'claude': ('low', 'medium', 'high', 'xhigh', 'max')}
BLENDER_MODES = ('auto', 'virtual', 'existing')


class AssetValidationError(ValueError):
    """The edited asset needs repair before it can be published."""


def _default_allow_blender_code() -> bool:
    return os.environ.get(ALLOW_BLENDER_CODE_ENV, '').strip().lower() in {'1', 'true', 'yes'}


@dataclass(frozen=True, kw_only=True)
class SessionOptions:
    """Backend, model, reasoning effort, Blender mode and limits for one agent session.

    ``max_turns`` and ``budget_usd`` apply to Claude, ``token_budget`` to Codex; an unset
    model, effort or limit uses the backend default (``DEFAULT_CODEX_*`` here, the limits in
    ``agent.backends``).
    """
    backend: str = 'codex'
    model: str | None = None
    effort: str | None = None
    blender_mode: str = 'auto'
    timeout_s: float = 900
    max_turns: int | None = None
    budget_usd: float | None = None
    token_budget: int | None = None
    max_repairs: int = 2
    allow_blender_code: bool = field(default_factory=_default_allow_blender_code)

    def __post_init__(self):
        if not isinstance(self.allow_blender_code, bool):
            raise ValueError('allow_blender_code must be a bool')
        if self.backend not in BACKENDS:
            raise ValueError(f'Unsupported agent backend: {self.backend}')
        if self.blender_mode not in BLENDER_MODES:
            raise ValueError(f'Unsupported Blender mode: {self.blender_mode}')
        if self.effort is not None and self.effort not in EFFORTS[self.backend]:
            raise ValueError(f'{self.backend} reasoning effort must be one of {", ".join(EFFORTS[self.backend])}')
        if self.backend == 'codex' and (self.max_turns is not None or self.budget_usd is not None):
            raise ValueError('Codex uses token_budget; max_turns and budget_usd apply to Claude')
        if self.backend == 'claude' and self.token_budget is not None:
            raise ValueError('token_budget applies to Codex')
        for value in (self.timeout_s, self.max_turns, self.budget_usd, self.token_budget):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError('Session limits must be positive and finite')
        for value in (self.max_turns, self.token_budget):
            if value is not None and int(value) != value:
                raise ValueError('Turn and token limits must be integers')
        if self.max_repairs < 0 or int(self.max_repairs) != self.max_repairs:
            raise ValueError('max_repairs must be a nonnegative integer')


@dataclass(frozen=True, kw_only=True)
class AgentOptions(SessionOptions):
    """An agent task (a named operation or free prompt) plus its session options."""
    prompt: str = ''
    task: str | None = None
    targets: tuple[str, ...] = ()
    anatomy_references: Mapping[str, str | Path] = field(default_factory=dict)
    include_major_branches: bool = False

    def __post_init__(self):
        super().__post_init__()
        validate_task_scope(self.task, self.targets, self.prompt, references=self.anatomy_references,
                            major_branching=self.include_major_branches)
        resolve_references(self.anatomy_references, self.include_major_branches)


def require_blender_code(options: SessionOptions) -> None:
    """Refuse to launch an LLM-driven Blender session unless explicitly opted in."""
    if not options.allow_blender_code:
        raise ValueError(
            'Agent editing runs unsandboxed Python in Blender with your user permissions. '
            f'Pass --allow-blender-code, set {ALLOW_BLENDER_CODE_ENV}=1, or pass '
            'allow_blender_code=True on trusted inputs only.'
        )
