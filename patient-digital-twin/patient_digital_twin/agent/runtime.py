# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse Blender or launch an owned GUI with the upstream MCP add-on."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

from .._cache import cache_directory

MCP_PACKAGE = 'mcp-for-blender==2.3.0'
MCP_PROTOCOL = 16  # Protocol shipped with the pinned server/add-on.
MCP_MIN_BLENDER_VERSION = (3, 0, 0)
BLENDER_VERSION = '5.1.2'
BLENDER_URL = f'https://download.blender.org/release/Blender5.1/blender-{BLENDER_VERSION}-linux-x64.tar.xz'
BLENDER_SHA256 = 'aaccb355f50183979b698bcce7467103a76261b5fa59f4972295842662a285fb'
VIRTUAL_DISPLAY_TOOLS = ('xvfb-run', 'xauth')
INSTALL_BLENDER = 'patient-digital-twin setup editing'
STARTUP_SCRIPT = Path(__file__).with_name('_blender_startup.py')


def headless() -> bool:
    """True on Linux without an X or Wayland display, where Blender needs Xvfb."""
    return platform.system() == 'Linux' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


def _supported_blender_version(version: str) -> bool:
    match = re.match(r'(?:Blender )?(\d+)\.(\d+)\.(\d+)', version)
    return bool(match and tuple(map(int, match.groups())) >= MCP_MIN_BLENDER_VERSION)


def _checked_blender(executable: str) -> str:
    try:
        result = subprocess.run([executable, '--version'], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f'{executable} --version failed ({error}). '
                           'Set BLENDER_EXECUTABLE to a working Blender installation.') from error
    version = result.stdout.strip().split('\n', 1)[0]
    if not _supported_blender_version(version):
        minimum = '.'.join(map(str, MCP_MIN_BLENDER_VERSION))
        raise RuntimeError(f'{executable}: {version!r} is incompatible with {MCP_PACKAGE}; '
                           f'Blender {minimum}+ is required. Set BLENDER_EXECUTABLE to a compatible installation.')
    return executable


def _managed_blender() -> Path:
    return cache_directory('blender') / f'blender-{BLENDER_VERSION}-linux-x64' / 'blender'


def find_blender() -> str | None:
    """Return a compatible Blender (BLENDER_EXECUTABLE, PATH, or the managed install), or None."""
    requested = os.environ.get('BLENDER_EXECUTABLE')
    if executable := shutil.which(requested or 'blender'):
        return _checked_blender(executable)
    if requested:
        raise FileNotFoundError(f'BLENDER_EXECUTABLE does not exist: {requested}')
    managed = _managed_blender()
    return _checked_blender(str(managed)) if managed.is_file() else None


def install_blender() -> str:
    """Download, verify and unpack the pinned Blender release into the managed cache."""
    if platform.system() != 'Linux' or platform.machine() not in {'x86_64', 'AMD64'}:
        raise RuntimeError('Automatic installation supports Linux x86_64; install Blender and set BLENDER_EXECUTABLE')
    destination = _managed_blender().parent
    cache = destination.parent
    cache.mkdir(parents=True, exist_ok=True)
    print(f'Installing Blender {BLENDER_VERSION} in {cache}', file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix='.install-', dir=cache) as temp:
        archive = Path(temp) / 'blender.tar.xz'
        digest = hashlib.sha256()
        with urllib.request.urlopen(BLENDER_URL, timeout=60) as response, archive.open('wb') as stream:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                stream.write(chunk)
        if digest.hexdigest() != BLENDER_SHA256:
            raise ValueError('Blender SHA-256 verification failed')
        # Resolve first: member targets are resolved, and the cache may sit behind a symlink.
        unpacked = Path(temp).resolve() / 'unpacked'
        unpacked.mkdir()
        with tarfile.open(archive) as package:
            # Python 3.10 also needs traversal/link checks when data_filter is unavailable.
            for member in package.getmembers():
                target = (unpacked / member.name).resolve()
                if not target.is_relative_to(unpacked) or member.isdev() or member.isfifo():
                    raise ValueError('Unsafe path in Blender archive')
                if member.issym() or member.islnk():
                    link = ((target.parent if member.issym() else unpacked) / member.linkname).resolve()
                    if not link.is_relative_to(unpacked):
                        raise ValueError('Unsafe link in Blender archive')
            if hasattr(tarfile, 'data_filter'):
                package.extractall(unpacked, filter='data')
            else:
                package.extractall(unpacked)
        try:
            (unpacked / destination.name).rename(destination)
        except OSError as error:
            # Another installer may have published the same version first.
            if error.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not (destination / 'blender').is_file():
                raise
    return _checked_blender(str(destination / 'blender'))


def _responding(host: str, port: int) -> bool:
    """Read-only upstream capability handshake; a listening socket alone is insufficient."""
    try:
        with socket.create_connection((host, port), timeout=1) as connection:
            connection.sendall(b'{"type":"get_addon_info","params":{}}')
            data = bytearray()
            while len(data) < 1024 * 1024:
                chunk = connection.recv(65536)
                if not chunk:
                    return False
                data.extend(chunk)
                try:
                    response = json.loads(data)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(response, dict) or not isinstance(response.get('result'), dict):
                    return False
                info = response['result']
                capabilities = info.get('capabilities')
                return (response.get('status') == 'success' and info.get('protocol_version') == MCP_PROTOCOL
                        and _supported_blender_version(str(info.get('blender_version', '')))
                        and isinstance(capabilities, list)
                        and all(name in capabilities for name in ('execute_code', 'get_scene_info')))
    except OSError:
        pass
    return False


def _python_beside_blender(path: str, executable: str) -> str:
    """Put the Blender executable's folder first on PATH.

    A Blender built on the system Python (e.g. Ubuntu's apt package) finds its Python home from the first
    ``python3.X`` on PATH. An active venv or a uv / pyenv / conda Python earlier on PATH would make it load
    that Python's site-packages instead of the system ones, and the MCP add-on then cannot import ``requests``.
    The system Python sits beside a system Blender; a Blender that bundles its own Python ignores PATH.
    """
    folder = str(Path(executable).resolve().parent)
    return os.pathsep.join([folder] + [entry for entry in path.split(os.pathsep) if entry and entry != folder])


@contextlib.contextmanager
def blender_session(workspace: Path, config: dict, mode: str = 'auto'):
    """Yield MCP configuration; close only a Blender/Xvfb process group we launched."""
    host = config.get('env', {}).get('BLENDER_HOST', '127.0.0.1')
    port = int(config.get('env', {}).get('BLENDER_PORT', '9876'))
    if host not in {'localhost', '127.0.0.1', '::1'}:
        # Blender reads and writes workspace paths directly, so it must share this machine's filesystem.
        raise RuntimeError(f'BLENDER_HOST={host} is not supported; Blender must run on this machine')
    if mode in {'auto', 'existing'} and _responding(host, port):
        yield config
        return
    if mode == 'existing':
        raise RuntimeError(f'No compatible Blender MCP session at {host}:{port}; '
                           f'{MCP_PACKAGE} requires add-on protocol {MCP_PROTOCOL}.')
    virtual = mode == 'virtual' or headless()
    prefix = []
    if virtual:
        if platform.system() != 'Linux' or any(shutil.which(tool) is None for tool in VIRTUAL_DISPLAY_TOOLS):
            raise RuntimeError('Virtual Blender requires Linux, xvfb-run and xauth (Ubuntu: sudo apt install xvfb xauth)')
        prefix = ['xvfb-run', '-a', '--server-args=-screen 0 1280x960x24 -nolisten tcp']
    executable = find_blender()
    if executable is None:
        raise RuntimeError(f'Blender is not installed. Run: {INSTALL_BLENDER}, or set BLENDER_EXECUTABLE.')
    addon = workspace / 'addon.py'
    # Load the add-on bundled with the same pinned upstream server; no user preferences are changed.
    subprocess.run(['uvx', '--from', MCP_PACKAGE, 'python', '-c',
                    'import shutil; from blender_mcp.addon_manager import get_bundled_addon_path; '
                    f'shutil.copyfile(get_bundled_addon_path(), {str(addon)!r})'], check=True, timeout=180)
    env = {key: value for key, value in os.environ.items() if key not in {'PYTHONHOME', 'PYTHONPATH'}}
    env['PATH'] = _python_beside_blender(env.get('PATH', ''), executable)
    env.update(BLENDERMCP_NO_UPDATE_CHECK='1', BLENDER_MCP_DISABLE_TELEMETRY='true')
    if virtual:
        env.pop('WAYLAND_DISPLAY', None)
        env.pop('WAYLAND_SOCKET', None)
        # Xvfb has no physical display. Keep its viewport GL context on Mesa;
        # CUDA workers run separately and still use the GPU. Respect an explicit
        # override for installations with a tested hardware-backed X server.
        env.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
    command = prefix + [executable, '--factory-startup', '--python', str(STARTUP_SCRIPT),
                        '--', str(addon), str(workspace / 'blender-ready.json')]
    with _running_blender(command, env, workspace) as port:
        yield {**config, 'env': {**config.get('env', {}), 'BLENDER_HOST': '127.0.0.1', 'BLENDER_PORT': str(port)}}


@contextlib.contextmanager
def _running_blender(command: list[str], env: dict[str, str], workspace: Path):
    """Own startup, readiness and cleanup; the caller only receives a ready port."""
    ready = workspace / 'blender-ready.json'
    ready.unlink(missing_ok=True)
    log_path = workspace / 'blender.log'
    with log_path.open('w') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=(os.name == 'posix'))
    blender_pid = None
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and process.poll() is None:
            if ready.is_file():
                info = json.loads(ready.read_text())
                port, blender_pid = info['port'], info['pid']
                if _responding('127.0.0.1', port):
                    yield port
                    return
            time.sleep(.1)
        raise RuntimeError('Blender failed to become ready:\n' + log_path.read_text(errors='replace')[-4000:])
    finally:
        _stop_blender(process, blender_pid)


def _stop_blender(process: subprocess.Popen, blender_pid: int | None) -> None:
    """Stop Blender first so xvfb-run can reap it and clean up its display."""
    with contextlib.suppress(ProcessLookupError):
        if os.name != 'posix':
            process.terminate()
        elif blender_pid is not None:
            os.kill(blender_pid, signal.SIGTERM)
        else:
            os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
    finally:
        if os.name == 'posix':
            with contextlib.suppress(ProcessLookupError):
                # xvfb-run signals Xvfb on exit but does not wait for its cleanup.
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    os.killpg(process.pid, 0)
                    time.sleep(.05)
                os.killpg(process.pid, signal.SIGKILL)
        process.wait()
