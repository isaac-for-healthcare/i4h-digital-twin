# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI option construction, validation guards, and resume dispatch."""
import argparse
from functools import partial

import pytest
from patient_digital_twin import __main__ as cli
from patient_digital_twin import _refinement_cli, texturing
from patient_digital_twin._refinement_cli import (
    add_refinement_arguments,
    pop_refinement_workflow,
)
from patient_digital_twin.agent import __main__ as agent_cli
from patient_digital_twin.texturing import TextureRuntime
from patient_digital_twin.workflow import PatientWorkflow


@pytest.fixture(autouse=True)
def installed_texture_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(_refinement_cli, 'TextureRuntime', partial(TextureRuntime, checkout=tmp_path))


def _parse(flags):
    parser = argparse.ArgumentParser()
    add_refinement_arguments(parser)
    return pop_refinement_workflow(vars(parser.parse_args(flags)))


def test_refinement_cli_options_and_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv('I4H_ALLOW_BLENDER_CODE', raising=False)
    assert _parse([]) is None
    assert _parse(['--no-cleanup']).cleanup is None

    ref_glb = tmp_path / 'reference.glb'
    ref_glb.write_bytes(b'glb')
    tile = tmp_path / 'tile.png'
    tile.write_bytes(b'tile')

    run = _parse([
        '--agent-task', 'complete', '--anatomy-reference', f'colon={ref_glb}',
        '--allow-blender-code',
        '--texture', f'liver={tile}', '--no-default-textures',
        '--texture-size', '1024', '--no-match-reference-color',
        '--smoothing-iterations', '40', '--workspace', str(tmp_path / 'work'),
    ])
    assert run.agent.task == 'complete' and run.agent.anatomy_references == {'colon': str(ref_glb.resolve())}
    assert set(run.textures) == {'liver'} and not run.default_textures
    assert run.texture_options.texture_size == 1024 and not run.texture_options.match_reference_color
    assert run.cleanup.smoothing_iterations == 40

    monkeypatch.setenv('I4H_ALLOW_BLENDER_CODE', '1')
    by_id = _parse(['--agent-task', 'repair', '--anatomy-reference', 'colon=voxel-man-colon-male-15882019'])
    assert by_id.agent.anatomy_references == {'colon': 'voxel-man-colon-male-15882019'}
    assert _parse(['--agent-task', 'refine', '--agent-target', 'liver']).cleanup is None


@pytest.mark.parametrize(('flags', 'message'), [
    (['--agent-model', 'gpt-6.1-terra'], '--agent-prompt'),
    (['--agent-prompt', 'Edit'], 'allow-blender-code'),
    (['--no-cleanup', '--smoothing-iterations', '1'], '--no-cleanup'),
    (['--agent-prompt', 'Edit', '--budget-usd', '2'], 'Codex uses'),
    (['--agent-backend', 'claude', '--agent-prompt', 'Edit', '--token-budget', '1000'], 'token_budget applies to Codex'),
    (['--agent-task', 'refine'], 'require --agent-target'),
    (['--agent-task', 'complete', '--agent-target', 'colon'], 'reference for every target'),
    (['--agent-task', 'texture', '--agent-target', 'liver', '--major-branching'], 'only to complete or repair'),
    (['--agent-task', 'texture', '--agent-target', 'liver', '--cleanup'], 'cannot request geometry cleanup'),
    (['--agent-task', 'texture', '--agent-target', 'liver', '--default-textures'], 'overwrite'),
])
def test_invalid_cli_combinations_fail_before_inference(flags, message, monkeypatch):
    monkeypatch.delenv('I4H_ALLOW_BLENDER_CODE', raising=False)
    with pytest.raises(ValueError, match=message):
        _parse(flags)


def test_top_level_and_agent_cli_validation_and_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('I4H_ALLOW_BLENDER_CODE', raising=False)
    monkeypatch.setattr(texturing.importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(ImportError, match='setup texture'):
        TextureRuntime()

    with pytest.raises(SystemExit) as no_opt_in:
        agent_cli.main(['--backend', 'codex', '--input', str(tmp_path / 'in.usdc'), '--output', str(tmp_path / 'out'), 'Edit.'])
    assert no_opt_in.value.code == 2 and '--allow-blender-code' in capsys.readouterr().err

    with pytest.raises(SystemExit) as bad_flag:
        agent_cli.main([
            '--backend', 'codex', '--input', str(tmp_path / 'in.usdc'),
            '--output', str(tmp_path / 'out'), '--max-turns', '10', 'Edit.',
        ])
    assert bad_flag.value.code == 2
    capsys.readouterr()

    calls = []
    monkeypatch.setattr(
        PatientWorkflow, 'resume', lambda ws, **kw: calls.append((ws, kw)) or (tmp_path / 'done.usdc')
    )
    assert cli.main(['resume', '--workspace', str(tmp_path), '--backend', 'claude', '--max-turns', '15', 'Finish.']) == 0
    assert calls[0][1]['agent_overrides'] == {'backend': 'claude', 'max_turns': 15, 'prompt': 'Finish.'}

    monkeypatch.setattr(PatientWorkflow, 'resume', lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError('missing')))
    with pytest.raises(SystemExit) as missing:
        cli.main(['resume', '--workspace', str(tmp_path)])
    assert missing.value.code == 2 and 'patient-digital-twin resume: error: missing' in capsys.readouterr().err
