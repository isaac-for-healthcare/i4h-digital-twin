# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blender startup script that serves the upstream Blender MCP add-on on a private port.

``runtime.blender_session`` runs this file with ``blender --python`` in Blender's own
interpreter, outside this package, so it imports only the standard library and Blender.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path


def start_addon() -> None:
    """Register the upstream add-on in this Blender process and report its private port."""
    # Blender provides bpy and gpu only inside its own interpreter.
    import bpy
    import gpu

    addon_path, ready_path = sys.argv[sys.argv.index('--') + 1:]
    spec = importlib.util.spec_from_file_location('i4h_blender_mcp', addon_path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load the upstream Blender MCP add-on')
    addon = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = addon
    spec.loader.exec_module(addon)
    addon.register()
    bpy.context.preferences.view.show_splash = False
    server = addon.BlenderMCPServer(host='127.0.0.1', port=0)
    bpy.types.blendermcp_server = server
    server.start()
    if not server.running:
        raise RuntimeError('Blender MCP add-on failed to start')
    ready = Path(ready_path)
    temporary = ready.with_suffix('.tmp')
    temporary.write_text(json.dumps({
        'port': server.socket.getsockname()[1], 'pid': os.getpid(),
        'display': os.environ.get('DISPLAY'), 'blender_version': bpy.app.version_string,
        'viewport_renderer': gpu.platform.renderer_get(),
        'viewport_vendor': gpu.platform.vendor_get(),
        'viewport_version': gpu.platform.version_get(),
        'software_gl_requested': os.environ.get('LIBGL_ALWAYS_SOFTWARE'),
    }))
    temporary.replace(ready)



if __name__ == '__main__':
    start_addon()
