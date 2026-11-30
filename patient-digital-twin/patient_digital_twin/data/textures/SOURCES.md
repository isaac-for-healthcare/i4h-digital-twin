# Packaged Texture Tile Provenance and Licensing

All 27 square PNG conditioning tiles in this directory are synthetic, non-diagnostic reference textures containing no patient imagery or protected health information. They are distributed with `patient-digital-twin` under the repository license (**Apache-2.0**).

## Upstream Model Licenses for Generated Outputs

When `--default-textures` or `--texture` is used, final 3D PBR textures (`base_color.png`, `roughness.png`) are synthesized by:

- [`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B) - **MIT License**
- [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) - **Meta DINOv3 License** (gated)

Redistribution of generated textures is subject to the applicable upstream model licenses, including the Meta DINOv3 License acceptable-use and attribution terms alongside MIT.

## Tile Inventory

| File | Surface | Provenance | License | SHA-256 |
| --- | --- | --- | --- | --- |
| `adrenal_capsule.png` | adrenal capsule | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `21eec20a72919dd23f3c6c63ebfbba5b381ced179fdc2dcbece0aa7f11d8a149` |
| `aorta.png` | adventitia | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `577090346828a704c1cb3adb54205ba9b05ef60e087d9a174c676e33d677fa8a` |
| `arterial_adventitia.png` | arterial adventitia | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `6c6fa59ef7c07927cb39e68d436e1d4f41825006f8053998b268b29ecc8c3ccb` |
| `bowel_serosa.png` | serosa | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `a988868188e0f326132aa941c07a67ba2dc51c9edd4048156bb6481f518767aa` |
| `brain.png` | pial surface over cerebral cortex | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `a14cc9c951e75759bc5f7912865320b7d55d0a0906aba20d5d803b258ae884ac` |
| `colon.png` | mucosa | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `773ed09e24054e8a18c37ceb96b1a6a1bf72cb40f09906a91aee35ac4cbbd6ee` |
| `cortical_bone.png` | external cortical bone | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `dc36e1b697f2b80136d78c81e30d9aa27cc8b39cbbaf6e61b11c1503eba6f5f0` |
| `costal_cartilages.png` | costal cartilage perichondrium | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `8162410a06b14aefe3ba99507bf8532ceb305686daaa6eec23fc2230ae2464a5` |
| `esophagus.png` | outer adventitial surface | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `0255415d028ca4c4d940f3391e56f23948d58b8fc3961ad8fca2499e9ec40240` |
| `gallbladder.png` | outer wall | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `ff1cb4bf44beb1aa73451032161411ccbea2cf91546f7b76a54c3b48265c8536` |
| `heart.png` | epicardium | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `f0245326a8301c0101781e305680afd13fd868df7cc5e5eec10b715f2cda56bc` |
| `intervertebral_discs.png` | outer annulus fibrosus | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `313bce97913b97a1f9bae8a4f9b5372e9162c2c0ae8b3e34c3a1a95b8d2c0a9b` |
| `kidney_left.png` | capsule | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `d61effcc48c9f4afa5c3b739e15c77f2eb19f4b9dd86cb94ed07b5cb29ca7874` |
| `kidney_right.png` | capsule | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `ab57313cab8307133c43d2e8c59b30104311ea5e0ecca9807e53e22cef178c90` |
| `liver.png` | capsule | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `0d257138dccf65397f1c3642a80187b466b4cae023d098908789eddca155a77d` |
| `lung.png` | visceral pleura | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `5189485965d59233ee1d356bd2b00a6321459eac08c78702f2e346cbc420e0fe` |
| `pancreas.png` | outer surface | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `284103f9879e5c9ee9684097519d8c9215454dd5a020788da6426ed116ebe4c9` |
| `prostate.png` | outer fibromuscular capsule | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `2f09414b9d91ef3af8859dfe2115a95e06290b9cdbf966111dd5fed2170c939b` |
| `renal_cyst_wall.png` | generic renal cyst outer wall | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `a0a23856be5c72b74623bb1cf95f0ca3a693b69f6d5b98f3ba91ab60539fd70b` |
| `skeletal_muscle.png` | muscle surface | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `1d9ab420c76e00c36b6502d4a24893c0b855de35178f5c863702a21342ccc696` |
| `spinal_cord.png` | pial surface of spinal cord | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `8b5b4e7c3b9028a5a2fa62ff7570d34ae18969fdf4d2e2f06102d68e76d75ebd` |
| `spleen.png` | capsule | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `4f46968799bec58c5e56acf5d4b9dde5057ad7311541919a0659fd93f597361a` |
| `stomach.png` | outer wall | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `d43fc3e13901316e44a34ef7ef8f140eadb5c7996ee953167dbfe0c656b799a2` |
| `thyroid_gland.png` | thyroid capsule | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `84f6e2f4f0ae4b5377289e0fc3e8b487f14c3939a0a52a58615b75544d0f2d1b` |
| `trachea.png` | outer tracheal wall and perichondrium | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `ac3ca61bceb86b0008af876e2e5e28560b729f92c8c1b386521fd1714cfb5f66` |
| `urinary_bladder.png` | outer wall | NVIDIA synthetic tissue appearance tile | Apache-2.0 | `84401bdb8678ce062469bcc8c26eb4883f968fe275d5f97f9083820ebbc72d66` |
| `venous_adventitia.png` | venous outer wall and adventitia | Synthetic tissue tile generated with OpenAI image generation | Apache-2.0 | `70f507671c3bb5c7c8dd7e73337268bcd01034cc08806763dc43972b0fd2b590` |
