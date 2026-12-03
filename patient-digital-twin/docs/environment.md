# Optional backend setup

Run these from the repository root with your `.venv` active (`source .venv/bin/activate`). Commands target Linux x86_64.

## PyTorch

Model inference and texturing need CUDA PyTorch 2.4+. Install it before the GPU extras so they keep your CUDA build:

```bash
uv pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
```

## Model inference

Install [PyTorch](#pytorch), then the inference extra and upstream model repo (add `./patient-digital-twin[dicom]` for DICOM input):

```bash
uv pip install -e './patient-digital-twin[nvsegment]'
git clone https://github.com/NVIDIA-Medtech/NV-Segment-CTMR.git
```

Follow the cloned repo's docs to download weights. For synthetic patients, install `nvgenerate` and clone [NV-Generate-CTMR](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR).

## Agent editing

```bash
uv pip install -e './patient-digital-twin[editing]'
patient-digital-twin setup editing
```

- Reuses a compatible local Blender (3.0+, built with USD support) or installs Blender 5.1.2 under `~/.cache/i4h/blender` (set `BLENDER_EXECUTABLE` on other platforms).
- Headless Linux needs `sudo apt install xvfb xauth`.
- Authenticate Claude or Codex before running; see [refinement & security](refinement.md#security).

## Texture generation

[`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B) (MIT) uses the gated [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) encoder (Meta DINOv3 License) — accept its terms on Hugging Face first, and comply with both upstream licenses when redistributing generated textures. Packaged conditioning tiles are documented in [`data/textures/SOURCES.md`](../patient_digital_twin/data/textures/SOURCES.md).

Requires Linux x86_64 with an NVIDIA GPU, `git`, `uv`, a C++ compiler, and a CUDA toolkit (`nvcc` / `CUDA_HOME`) matching `torch.version.cuda` (tested with PyTorch 2.6.0+cu124 and CUDA 12.9).

```bash
git lfs pull
uv pip install -e './patient-digital-twin[texture]'
hf auth login
patient-digital-twin setup texture
```

`setup texture` compiles the pinned CUDA extensions (`utils3d`, `CuMesh`, `FlexGEMM`, `nvdiffrast`, `o-voxel`, `flash-attn==2.7.3`) under `~/.cache/i4h/texture`. Weights download into the standard Hugging Face cache on first run.
