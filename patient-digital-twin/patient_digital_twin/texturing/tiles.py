# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tissue tiles that condition TRELLIS.2 texturing."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..anatomy import canonical_name, is_vessel
from ..vessels import is_vein

DEFAULT_TILES = Path(__file__).resolve().parents[1] / 'data' / 'textures'
_LFS_POINTER_HEADER = b'version https://git-lfs.github.com/spec/v1'


@dataclass(frozen=True)
class TextureReference:
    """An image tile that conditions TRELLIS.2 texturing."""
    image: Path
    metadata: dict = field(default_factory=dict)

    def validate(self) -> None:
        if not self.image.is_file():
            raise FileNotFoundError(f'Texture tile not found: {self.image}')
        with self.image.open('rb') as stream:
            header = stream.read(len(_LFS_POINTER_HEADER))
        if header == _LFS_POINTER_HEADER:
            raise ValueError(
                f'Texture tile is an unfetched Git LFS pointer: {self.image}. '
                'Run `git lfs pull` in the repository checkout before installing or texturing.'
            )

    @classmethod
    def load(cls, path: str | Path) -> TextureReference:
        path = Path(path).expanduser().resolve()
        reference = cls(path, {'file': path.name})
        reference.validate()
        return reference


class MissingTextureDefault(ValueError):
    """No registered organ or tissue-family tile exists for this structure."""


def default_texture_reference(organ: str) -> TextureReference:
    """Load the packaged tile for ``organ``; never substitute an unrelated tissue."""
    name = canonical_name(organ)
    direct = DEFAULT_TILES / f'{name}.png'
    if direct.is_file():
        return TextureReference(direct, {'file': direct.name, 'selection': {'structure': name, 'default': name,
                                                                            'match': 'organ'}})
    families = json.loads((DEFAULT_TILES / 'defaults.json').read_text())
    key = next((tile for tile, structures in families.items() if name in structures), None)
    if key is None and is_vessel(name):
        key = 'venous_adventitia' if is_vein(name) else 'arterial_adventitia'
    if key is None:
        raise MissingTextureDefault(
            f'No default texture for {organ!r}; supply a texture override or '
            'set default_textures=False to texture only explicitly selected organs'
        )
    image = DEFAULT_TILES / f'{key}.png'
    return TextureReference(image, {'file': image.name, 'selection': {'structure': name, 'default': key,
                                                                      'match': 'tissue_family'}})
