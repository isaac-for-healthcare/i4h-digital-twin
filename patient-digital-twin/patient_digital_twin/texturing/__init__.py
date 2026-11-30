# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-mesh texturing; TRELLIS.2 inference runs in a separate CUDA worker process."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO

import numpy as np

from ..anatomy import MeshGeometry, SurfaceMaterial
from ..geometry import validate_triangles
from ._trellis import MODEL, MODEL_REVISIONS
from .tiles import MissingTextureDefault, TextureReference, default_texture_reference

# The CUDA worker script, run in a separate process.
WORKER = Path(__file__).with_name('_trellis.py')

__all__ = ['MissingTextureDefault', 'TextureOptions', 'TextureReference', 'TextureResult', 'TextureRuntime',
           'TextureWorker', 'check_runtime', 'default_texture_reference', 'texture_mesh']


@dataclass(frozen=True)
class TextureOptions:
    seed: int = 42
    resolution: int = 640
    texture_size: int = 2048
    steps: int = 12
    roughness: float = 0.35
    match_reference_color: bool = True

    def __post_init__(self):
        integers = (self.seed, self.resolution, self.texture_size, self.steps)
        if (not np.isfinite([*integers, self.roughness]).all()
                or any(int(value) != value for value in integers)
                or self.seed < 0 or self.resolution < 256 or self.resolution % 16
                or self.texture_size < 64 or self.steps < 1 or not 0 <= self.roughness <= 1
                or not isinstance(self.match_reference_color, bool)):
            raise ValueError('Invalid texture seed, resolution, size, steps, or roughness')


def _installed_trellis_checkout() -> Path:
    spec = importlib.util.find_spec('trellis2')
    if spec is None or spec.origin is None:
        raise ImportError('TRELLIS.2 is not installed. Run: patient-digital-twin setup texture')
    return Path(spec.origin).resolve().parent.parent


@dataclass(frozen=True)
class TextureRuntime:
    checkout: Path = field(default_factory=_installed_trellis_checkout)
    timeout_s: float = 900

    def __post_init__(self):
        if not np.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError('Texture timeout must be positive and finite')


@dataclass(frozen=True)
class TextureResult:
    mesh: MeshGeometry
    workspace: Path
    metadata: dict


def check_runtime(runtime: TextureRuntime) -> dict:
    """Check the external environment and identify the worker/model dependencies."""
    root = Path(runtime.checkout).expanduser().resolve()
    if not (root / 'trellis2/pipelines/trellis2_texturing.py').is_file():
        raise FileNotFoundError(f'Expected a TRELLIS.2 checkout: {root}')
    result = subprocess.run(
        [sys.executable, str(WORKER), '--check', str(root)],
        capture_output=True, text=True, check=False, timeout=min(runtime.timeout_s, 180),
    )
    if result.returncode:
        raise RuntimeError('TRELLIS.2 preflight failed:\n' + result.stderr[-4000:])
    return json.loads(result.stdout.splitlines()[-1])


class TextureWorker:
    """Persistent TRELLIS.2 subprocess that keeps weights loaded across multiple meshes.

    Started lazily on the first uncached mesh and shut down cleanly on exit, so cached
    runs spawn nothing and GPU memory is always released when the context closes.
    """

    def __init__(self, runtime: TextureRuntime, model: str = MODEL) -> None:
        self.runtime = runtime
        self.model = model
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr: IO[bytes] | None = None
        self._rx_buffer = bytearray()

    def __enter__(self) -> TextureWorker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _start(self) -> None:
        if self._proc is not None:
            return
        trellis_root = str(Path(self.runtime.checkout).expanduser().resolve())
        self._rx_buffer.clear()
        self._stderr = tempfile.TemporaryFile(mode='w+b')
        self._proc = subprocess.Popen(
            [sys.executable, str(WORKER), '--serve', trellis_root, self.model],
            cwd=trellis_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            bufsize=0,
        )
        try:
            reply = self._read_reply(self.runtime.timeout_s)
        except Exception:
            tail = self._read_stderr_tail()
            self.close()
            raise RuntimeError(f'TRELLIS.2 worker failed to start:\n{tail}') from None
        if not reply or not reply.get('ready'):
            tail = self._read_stderr_tail()
            self.close()
            raise RuntimeError(f'TRELLIS.2 worker exited before ready:\n{tail}')

    def _read_stderr_tail(self, limit: int = 4000) -> str:
        if self._stderr is None:
            return ''
        self._stderr.flush()
        self._stderr.seek(0)
        return self._stderr.read().decode('utf-8', errors='replace')[-limit:]

    def _diagnostics(self, work: Path) -> str:
        log = work / 'texture.log'
        if log.is_file() and log.stat().st_size > 0:
            return f'diagnostics: {log}'
        tail = self._read_stderr_tail()
        return f'diagnostics: {log}\n{tail}' if tail else f'diagnostics: {log}'

    def _read_reply(self, timeout_s: float) -> dict | None:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while b'\n' not in self._rx_buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise subprocess.TimeoutExpired(self._proc.args, timeout_s)
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                self._rx_buffer.extend(chunk)
        if b'\n' not in self._rx_buffer:
            return None
        line, _, rest = self._rx_buffer.partition(b'\n')
        self._rx_buffer = bytearray(rest)
        return json.loads(line.decode('utf-8'))

    def run(self, work: Path) -> None:
        """Texture one prepared attempt directory using the resident pipeline."""
        self._start()
        assert self._proc is not None and self._proc.stdin is not None
        payload = (json.dumps({'work': str(work)}) + '\n').encode('utf-8')
        try:
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
            reply = self._read_reply(self.runtime.timeout_s)
        except subprocess.TimeoutExpired:
            self.close()
            raise
        except (OSError, ValueError):
            details = self._diagnostics(work)
            self.close()
            raise RuntimeError(f'TRELLIS.2 texturing failed; {details}') from None
        if reply is None:
            details = self._diagnostics(work)
            self.close()
            raise RuntimeError(f'TRELLIS.2 texturing failed; {details}')
        if not reply.get('ok'):
            raise RuntimeError(f'TRELLIS.2 texturing failed; {self._diagnostics(work)}')

    def close(self) -> None:
        proc, self._proc = self._proc, None
        stderr, self._stderr = self._stderr, None
        self._rx_buffer.clear()
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
        if stderr is not None:
            stderr.close()


def texture_mesh(
    mesh: MeshGeometry, reference: TextureReference, options: TextureOptions | None = None, *,
    runtime: TextureRuntime, workspace: str | Path, identity: dict | None = None,
    worker: TextureWorker | None = None,
) -> TextureResult:
    """Generate appearance on an existing mesh without modifying its vertices or triangles.

    The returned mesh is the input mesh plus one UV per triangle corner and a material, so
    texture seams never duplicate vertices and mesh repair has nothing to merge.
    Completed inference is reused for identical geometry, tile, options and model
    identity. Each attempt has its own directory; failures retain their diagnostics.
    Pass identity=check_runtime(runtime) when texturing several meshes to run the
    preflight once instead of once per mesh, and worker=TextureWorker(runtime) to keep
    the model weights loaded across meshes.
    """
    from PIL import Image

    options = options or TextureOptions()
    reference.validate()
    if mesh.vertices is None or mesh.faces is None:
        raise ValueError("Texturing requires a nonempty mesh")
    vertices, faces = validate_triangles(mesh.vertices, mesh.faces)
    with Image.open(reference.image) as image:
        if image.width != image.height:
            raise ValueError('Texture conditioning requires a square image')
    identity = check_runtime(runtime) if identity is None else identity
    config = dict(asdict(options), texture_square=str(reference.image),
                  trellis_root=str(Path(runtime.checkout).expanduser().resolve()),
                  model=MODEL, model_revisions=dict(MODEL_REVISIONS))
    digest = hashlib.sha256(json.dumps([config, identity], sort_keys=True).encode())
    for array in (vertices, faces):
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    digest.update(reference.image.read_bytes())
    root = Path(workspace).expanduser().resolve() / digest.hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    for marker in sorted(root.glob('attempt-*/complete.json')):
        return _load_result(vertices, faces, marker.parent, options, reference)
    work = Path(tempfile.mkdtemp(prefix='attempt-', dir=root))
    np.savez(work / 'mesh.npz', vertices=vertices, faces=faces)
    (work / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    if worker is not None:
        worker.run(work)
    else:
        with (work / 'texture.log').open('w') as log:
            result = subprocess.run(
                [sys.executable, str(WORKER), str(work)],
                cwd=config['trellis_root'], stdout=log, stderr=subprocess.STDOUT,
                check=False, timeout=runtime.timeout_s,
            )
        if result.returncode:
            raise RuntimeError(f'TRELLIS.2 texturing failed; diagnostics: {work / "texture.log"}')
    output = _load_result(vertices, faces, work, options, reference)
    (work / 'complete.json').write_text(json.dumps(output.metadata, indent=2) + '\n')
    return output


def _load_result(vertices, faces, work, options, reference) -> TextureResult:
    with np.load(work / 'textured.npz', allow_pickle=False) as arrays:
        vertex_map, output_faces = arrays['vertex_map'], arrays['faces']
        if (vertex_map.ndim != 1 or not len(vertex_map)
                or not np.issubdtype(vertex_map.dtype, np.integer)
                or vertex_map.min() < 0 or vertex_map.max() >= len(vertices)):
            raise ValueError('Invalid texture source vertex mapping')
        _, output_faces = validate_triangles(vertices[vertex_map], output_faces)
        # The atlas keeps every source triangle in order, so its corners are the source corners.
        if not np.array_equal(vertex_map[output_faces], faces):
            raise ValueError('Texture unwrapping changed the source triangles')
        uv = arrays['uv']
        if uv.shape != (len(vertex_map), 2) or not np.isfinite(uv).all():
            raise ValueError('Invalid texture UVs')
        corner_uv = uv[output_faces]
        from PIL import Image
        for name in ('base_color.png', 'roughness.png'):
            if not (work / name).is_file():
                raise ValueError(f'Missing generated texture: {name}')
            with Image.open(work / name) as image:
                image.verify()
        material = SurfaceMaterial(str(work / 'base_color.png'), str(work / 'roughness.png'), options.roughness)
        geometry = MeshGeometry(vertices.copy(), faces.copy(), corner_uv, material)
        metadata = dict(options=asdict(options), reference=reference.metadata,
                        generation=json.loads((work / 'config.json').read_text()))
        return TextureResult(geometry, work, metadata)
