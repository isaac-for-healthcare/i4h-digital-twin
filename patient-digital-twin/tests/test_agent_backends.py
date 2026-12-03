# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Claude backend: the SDK reader limit fits look images, and an unreadable CLI message is reported plainly."""
import pytest

claude_agent_sdk = pytest.importorskip('claude_agent_sdk')

from patient_digital_twin.agent import backends  # noqa: E402

SDK_DEFAULT_BUFFER = 1024 * 1024  # claude_agent_sdk/_internal/transport/subprocess_cli.py _DEFAULT_MAX_BUFFER_SIZE


class FakeResult:
    """Stands in for ResultMessage: one successful turn."""
    is_error, subtype, num_turns, total_cost_usd, session_id = False, 'success', 1, 0.01, 'session'
    content: list = []


@pytest.fixture
def fake_sdk(monkeypatch):
    """Replace query with a fake; ``seen`` collects the options of each call, ``error`` makes it raise."""
    state = {'seen': [], 'error': None}

    async def query(prompt, options):
        state['seen'].append(options)
        if state['error'] is not None:
            raise state['error']
        yield FakeResult()

    monkeypatch.setattr(claude_agent_sdk, 'query', query)
    monkeypatch.setattr(claude_agent_sdk, 'ResultMessage', FakeResult)
    return state


def run(tmp_path):
    backends.run_claude('repair the aorta', tmp_path, {'command': 'true', 'args': []}, None, 30, 5.0, timeout_s=60)


def test_claude_reader_buffer_fits_large_look_results(tmp_path, fake_sdk):
    run(tmp_path)
    (options,) = fake_sdk['seen']
    # None = the SDK default (1 MiB), which a multi-view look result exceeds (NVBug 7191709).
    assert options.max_buffer_size is not None and options.max_buffer_size >= 16 * SDK_DEFAULT_BUFFER


def test_unreadable_cli_message_is_a_clear_error(tmp_path, fake_sdk):
    limit = 32 * SDK_DEFAULT_BUFFER
    fake_sdk['error'] = claude_agent_sdk.CLIJSONDecodeError(
        f'JSON message exceeded maximum buffer size of {limit} bytes', ValueError(f'Buffer size {limit + 1}'))
    with pytest.raises(RuntimeError, match=r'Claude session ended: a message from the Claude CLI could not be read') \
            as raised:
        run(tmp_path)
    assert f'maximum buffer size of {limit} bytes' in str(raised.value)
    assert 'saved edits retained' in str(raised.value)
    assert isinstance(raised.value.__cause__, claude_agent_sdk.CLIJSONDecodeError)
