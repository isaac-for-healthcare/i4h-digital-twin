# Patient refinement and agent editing

`PatientWorkflow` adds optional surface cleanup, Blender agent editing, and TRELLIS.2 texturing around USD and bundle export:

```text
mesh repair → cleanup → mesh repair → optional agent edit → optional texturing → centerlines & export
```

## Surface cleanup

Enabled by default (`CleanupOptions`, `prepare_surface`); pass `--no-cleanup` / `cleanup=None` to skip.

- Runs 60 iterations of windowed-sinc smoothing (`pass_band=0.01`, relaxing automatically to keep volume/area drift ≤ 2%) and fills holes up to `hole_radius_mm=2.0`.
- Runs `HumanBody.repair` before and after cleanup; already-textured structures are skipped so UVs stay intact.

## Texture generation

- `--default-textures` applies packaged synthetic tiles from [`data/textures/`](../patient_digital_twin/data/textures/SOURCES.md) (Apache-2.0, no patient imagery; Git LFS must be fetched) via TRELLIS.2; organs without a default keep their existing material unless `--missing-texture error` is set.
- `--texture ORGAN=IMAGE.png` overrides an organ with any square image file.
- Vertices and triangles stay unchanged; UVs are stored per corner (`faceVarying` `st`).
- Generated PBR textures are synthesized by [`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B) (MIT) conditioned with [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (gated Meta DINOv3 License); redistributing generated textures must comply with both upstream model licenses.

## Agent editing

Drives [Blender MCP](https://github.com/ahujasid/blender-mcp) (2.3.0) with Claude or Codex, inline via `patient-digital-twin` or standalone via `patient-digital-twin-agent`.

### Security

`execute_blender_code` runs agent-written Python inside Blender as your user (your files, network, and processes) with auto-approval. Opt in via `--allow-blender-code`, `I4H_ALLOW_BLENDER_CODE=1`, or `allow_blender_code=True` (an explicit argument overrides the environment variable).

- Codex's sandbox applies only to Codex's own tools, not Blender; Claude has only the Blender tools.
- Prompts, references, and patient assets all influence generated code — run only on trusted inputs, ideally in a dedicated user, container, or VM.

### Tasks and anatomy references

Pass `--agent-task` (`complete`, `repair`, `refine`, `texture`) + `--agent-target`, or free-form `--agent-prompt`.

- `complete` and `repair` require `--anatomy-reference ORGAN=REF` for non-vessel targets; vessels without a reference use the patient CT (`ct.npy` + `ct.json`).
- `REF` is a local `.glb` path or a built-in catalog ID (cached in `~/.cache/i4h/references`, override via `I4H_REFERENCE_CACHE`):
  - `hra-blood-vasculature-male-v1.3`, `hra-blood-vasculature-female-v1.3`
  - `hra-large-intestine-male-v1.3`, `hra-large-intestine-female-v1.3`
  - `voxel-man-aorta-male-15882019`, `voxel-man-colon-male-15882019`
- Add `--major-branching` to include named major branches on supported vascular references.
- Reference credits (CC BY 4.0): [HRA v1.3](https://purl.humanatlas.io/) and [VOXEL-MAN Visible Human Male](https://doi.org/10.5281/zenodo.15882019).

### Runtime, validation, and recovery

- **Blender modes (`--blender-mode`)**: `auto` (reuse local MCP or launch Blender/Xvfb), `virtual` (private Xvfb), `existing` (attach only).
- **Backends**: Codex defaults to `gpt-6.2-astra` (`low` effort, `--token-budget 100000`); Claude uses SDK defaults (`--max-turns 30`, `--budget-usd 5`). `--timeout` defaults to 900s.
- **Validation**: Preserves mesh identities (`i4h_path`), CT, visibility, and bundle contracts; regenerates centerlines/vessel regions on geometry edits. Meshes that `quality.repair` would change fail back to the agent (up to `--max-repairs`, default 2).
- **Recovery**: Failed runs retain the workspace (`input.usdc`, `task_prompt.txt`, `mcp.log`, and `edited.blend` once saved) so `resume` continues from the last save or restarts from the prepared input:

```bash
patient-digital-twin-agent finalize --workspace output/.asset-edit-xxxxx --output recovered
I4H_ALLOW_BLENDER_CODE=1 patient-digital-twin-agent resume --workspace output/.asset-edit-xxxxx \
  --output repaired --backend codex 'Close the open gap on the aorta.'
```

## Examples

```bash
export I4H_ALLOW_BLENDER_CODE=1  # or pass --allow-blender-code per command

# Cleanup + agent refine + default textures
patient-digital-twin --source nvsegment --input ct.nii.gz \
  --classes liver gallbladder colon aorta --format bundle \
  --cleanup --agent-task refine --agent-target liver \
  --blender-mode virtual --default-textures --output output/refined

# Complete a colon with a built-in reference
patient-digital-twin --source nvsegment --input ct.nii.gz \
  --classes colon --format bundle --cleanup \
  --agent-task complete --anatomy-reference colon=voxel-man-colon-male-15882019 \
  --blender-mode virtual --output output/colon-complete

# Standalone edit on an existing bundle
patient-digital-twin-agent --backend codex \
  --input output/baseline/patient_twin.yaml --output output/edited \
  'Smooth the liver surface and give it a realistic capsule material.'
```

```python
from patient_digital_twin import CleanupOptions, PatientWorkflow

manifest = PatientWorkflow(cleanup=CleanupOptions(hole_radius_mm=2.0)).run(
    body, "output/cleaned", format="bundle", vessel_names=["aorta"]
)
```
