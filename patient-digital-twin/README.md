# Patient Digital Twin

Turn a 3D segmentation (or CT/MR scan) into named anatomy meshes with optional
surface cleanup, Blender agent refinement, PBR texturing, vessel or airway
centerlines, attached CT, and OpenUSD or i4h-workflows bundle export.

![Raw segmentation to cleaned, textured, and agent-refined abdominal anatomy](docs/images/abdomen_3stage.jpg)

From raw segmentation meshes to smoothed, TRELLIS.2-textured, and
Blender-agent-refined anatomy.

```mermaid
flowchart LR
    S["Segmentation or CT/MR"] --> I["Import / Segment"] --> B["HumanBody"]
    B --> R["Optional: clean, agent edit & texture"]
    B --> C["Optional: extract centerlines"]
    T["Optional: matching CT"] --> V["attach_scan"]
    B --> V
    B --> E["Export"]
    R --> E
    C --> E
    V --> E
    E --> U["USD file"]
    E --> W["Patient bundle"]
```

## Install

Python 3.10+, from the repository root:

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e './patient-digital-twin[pipeline]'
```

`pipeline` covers meshing, centerlines, and USD/bundle export (CPU-only for the steps below). For mesh extraction alone, install `./patient-digital-twin`.

Optional backends (see [backend setup](docs/environment.md)):

| Workflow | Setup |
| --- | --- |
| DICOM input | `uv pip install -e './patient-digital-twin[dicom]'` |
| CT/MR model inference | [NV-Segment / NV-Generate](docs/environment.md#model-inference) |
| Blender agent editing (Claude / Codex) | [Agent editing](docs/environment.md#agent-editing) ([security](docs/refinement.md#security)) |
| Generated textures (TRELLIS.2) | [Texture generation](docs/environment.md#texture-generation) (`git lfs pull` first) |

## 1. Load a segmentation and extract meshes

Use the bundled [s0011 CT and masks](examples/data/README.md). Fetch its CT with
Git LFS first (`git lfs pull`). The following Python snippets run in sequence from
the repository root and use new output directories.

```python
from pathlib import Path
from patient_digital_twin import HumanBody, SegmentationImporter

sample = Path("patient-digital-twin/examples/data/s0011")
importer = SegmentationImporter(sample / "segmentations", names=["aorta"])
body = HumanBody(importer.to_anatomy_collection())
aorta = body.anatomy.structures["aorta"]
vertices = aorta.body_vertices  # XYZ meters in the shared body frame.
faces = aorta.faces             # Triangle vertex indices.
```

To hide a mesh without deleting it, set `aorta.enabled = False`; set it to `True`
to restore it. YAML configuration policies are no longer supported.

For a single label volume, pass its matching ID-to-name dictionary instead.
Directory inputs use binary-mask filenames as names; `names` selects masks before
loading them. Masks may overlap: each structure keeps its own voxels, and bundle
navigation masks use the union of the selected vessels. No model inference is needed to use the supplied s0011 masks.

## 2. Optionally extract centerlines

Continue with the same `body`:

```python
body.extract_topology(names=["aorta"], spacing_m=0.0015)
graph = aorta.centerline
points, edges, radii = graph.points, graph.edges, graph.radii
```

Points and radii use the mesh's **local meters**; edges index the points.
Each mesh is voxelized at that spacing and skeletonized. Stored graphs
are included when exporting USD or a patient bundle. Skip this step for meshes only.

## 3. Optionally attach CT

Load the matching CT in Hounsfield units. It must share the segmentation's
physical coordinate frame; the affine carries its spacing, orientation, and origin.

```python
from patient_digital_twin.scan_volume import from_nifti

body.attach_scan(from_nifti(sample / "ct.nii.gz"))
```

`attach_scan` preserves the source array axes, spacing, orientation, origin, and
units for export, including oblique acquisitions. NIfTI uses its original IJK
array and RAS affine; unspecified spatial units are interpreted as millimeters.
The lower-level `attach_imaging` API accepts KJI arrays with an IJK-to-RAS-meter affine.

## 4. Export

Choose a standalone USD or a bundle with separate arrays:

```python
body.export_to_usd("patient.usdc")
# Or:
manifest = body.export_patient_twin("patient_bundle")
```

Both include stored centerlines and attached CT when present. The bundle directory
must be new. Export does not resample, reorient, or center the source scan.

```mermaid
flowchart TD
    E["export_patient_twin"] --> A["Always: patient_twin.yaml + patient_anatomy.usdc"]
    A --> G["With stored graphs: centerline attributes on anatomy prims"]
    E --> T["With CT: volume.npy + volume.yaml"]
    T --> V["With vessel_names: vessel_mask.npy + centerline_*.npy + vessel_regions.yaml"]
```

For **i4h-workflows navigation**, attach CT and request the vessels explicitly:

```python
manifest = body.export_patient_twin(
    "navigation_bundle", vessel_names=["aorta"], ct_exterior=True
)
```

The exporter rasterizes the requested vessel meshes onto the source CT grid, placed
exactly as in the exported USD (including any registration passed to `attach_scan`),
and calculates navigation centerlines from that mask. Skeletonization uses a temporary LPS-ordered
view for consistent results; points are mapped back to the native scan frame.
For label imports this reproduces the
source labels voxel for voxel, apart from the stray islands the quality check removes. It does
not close the mask. This works without step 2; `ct_exterior=True` adds a CT-derived patient envelope.

### Quality check before export

`export_patient_twin` and `export_to_usd` first fix simple errors, in place, and the
bundle's `patient_twin.yaml` records them under `quality`:

- **Meshes** (`body.repair()`): faces on non-finite vertices, coincident vertices (common
  in STL files), degenerate faces, repeated faces and back-to-back pairs are removed, as
  are disconnected islands under 1% of a structure's faces (stray segmentation voxels; structure groups such as the costal cartilages keep all their parts).
  The export repairs what it writes; your `body` is left as it was (`body.repair()` repairs it in place).
- **Vessel gaps**: before skeletonizing the navigation centerline, a vessel piece within
  `max_gap_m` (default 5 mm) of a larger piece of the same circulation is joined to it by a
  tube as wide as the narrower vessel. In the s0011 example the left subclavian artery is
  labelled 3 mm short of the aorta, so without the bridge it would be a separate tree.
  Arteries never join veins, and the portal and pulmonary vessels never join the systemic
  ones. The bridge's centerline edges belong to the joining vessel; `vessel_mask.npy` keeps
  the unbridged labels.

```yaml
quality:
  mesh_repairs: {femur_right: {island_faces: 180, unreferenced_vertices: 92}}
  centerline_bridges:
  - {from: subclavian_artery_left, to: aorta, gap_mm: 3.0}
  centerline_components: 1
```

Pass `repair_body=False` to export the anatomy exactly as imported, or `max_gap_m=None`
to keep the repairs but skip bridging.

The command-line `--format bundle` pipeline checks that the final navigation
centerline has one connected component, including isolated nodes, after the
existing gap repair. A disconnected graph fails the build with the selected
vessels and component count; no output bundle is published. This also applies
when cleanup or refinement is enabled. It catches the legacy catheter solver's
connectivity requirement before simulation startup (NVBug 7198901).

If the check fails, inspect the segmentation and repair the gaps or select one
connected vessel network before rebuilding. No additional connections or component
removal are performed by this check. Subject IDs such as `s0058`, `s0223` or `s0250`
do not establish legacy-solver compatibility: check each generated bundle before
using it for recording or training. Passing connectivity alone does not qualify
the subject's anatomy, solver stability or task success.

Python callers exporting general anatomy with intentionally separate vessel
networks retain that capability. Use
`body.export_patient_twin(..., require_connected_centerline=True)` or the same
keyword on `PatientWorkflow.run` when preparing a legacy navigation bundle.

Schema-2 bundles preserve **scan array order** for CT and masks. Meshes and
navigation points/radii use the **scan physical frame and units**, declared in
`patient_twin.yaml`; `volume.yaml` records the full array-to-world affine and
source provenance. Read these fields rather than assuming ZYX, LPS, or millimeters.
Navigation centerlines support orthogonal grids, including oblique rotations;
sheared grids require explicit downstream resampling before centerline extraction.
Simulator placement belongs to the consuming workflow. HU → μ conversion belongs
to sensor-simulation, with `linear` (default) and `interventional` presets.

### Vessel regions and stiffness

Each vessel in `vessel_names` becomes its own physics region, so a simulator can
give the aorta, the iliac arteries and a femoral artery different wall stiffness.
The navigation centerline stays one connected graph across vessel junctions; the
bundle adds which vessel each edge belongs to:

| File | Content |
| --- | --- |
| `centerline_regions.npy` | int32 region ID for each row of `centerline_edges.npy` |
| `vessel_regions.yaml` | Region ID → vessel name, and each vessel's wall Young's modulus |

```yaml
schema_version: 1
default: unassigned
branches: {0: aorta, 1: iliac_artery_right, 2: iliac_artery_left}
young_modulus_kpa: {aorta: 400.0, iliac_artery_right: 400.0, iliac_artery_left: 400.0}
territory: {aorta: aortic, iliac_artery_right: aortic, iliac_artery_left: aortic}
```

The exporter rasterizes each vessel separately; where two overlap, the vessel listed
first in `vessel_names` keeps the voxel. Every centerline point lies on one voxel, and
an edge belongs to the vessel of its first point. The YAML file header cites the
sources it used. `write_artifacts(scan, output, vessel_mask=labels, vessel_names=names)`
writes the same files from a label volume in which value `i` is `names[i - 1]`.

`vessel_regions.yaml` is an i4h-physics-simulation vessel region sidecar, and the
sidecar schema is the contract between the two repositories: the twin sets each
vessel's stiffness, and the simulation consumes it. Region IDs are the centreline
branch IDs; the simulation's `rod_pbd_material` starts each region's bend and twist
multipliers at E / reference (see `numerical_sim/endoluminal/vessel-regions.md`
there). `territory` names each systemic artery's territory: `aortic`, `peripheral`,
`cerebral` or `coronary`. The simulation's `vascular_templates.yaml` is a copy of
`vessels.TERRITORY_STIFFNESS`, used for regions that name a territory but no modulus,
and its tests check the copy against this table. The moduli are literature defaults,
not patient measurements:

| E (kPa) | Territory | Vessels | Source |
| --- | --- | --- | --- |
| 400 | aortic | Aorta (and its segments), brachiocephalic trunk, common carotid, subclavian, renal, common iliac (`iliac_artery`) | Wang & Parker 2004, Table 1 |
| 800 | peripheral | Cervical internal and external carotid, vertebral, external iliac, femoral, popliteal; any other artery | Wang & Parker 2004, Table 1 |
| 1600 | peripheral | Internal iliac | Wang & Parker 2004, Table 1 |
| 1600 | cerebral | Basilar, middle, anterior and posterior cerebral, anterior and posterior communicating | Alastruey et al. 2007, Table 1 |
| 1480 | coronary | `coronary_arteries` (TotalSegmentator's single label), left and right coronary, left main, left anterior descending, left circumflex | Seo et al. 2020, from the tensile tests of Karimi et al. 2013 |
| 21 / 23 / 40 / 38 / 66 | — | Superior vena cava / inferior vena cava / brachiocephalic vein / iliac vein / femoral vein | Derived from Müller & Toro 2014, Table 8 |
| 50 | — | Portal and splenic vein; any other vein (name contains `vein` or `vena`) | Derived from Müller & Toro 2014 |
| 260 | — | Pulmonary artery and pulmonary vein | Derived from Qureshi et al. 2014 |

Territories are stiffness classes of the sources, not anatomical regions: the
cervical carotid and vertebral arteries are medium arteries in Wang & Parker and so
are `peripheral`. The coronary value is the mean of 1.48 ± 0.24 MPa from post-mortem
uniaxial tests; the intracranial value is the one modulus Alastruey et al. use for
every circle of Willis segment. NV-Segment, NV-Generate and TotalSegmentator's `total`
task segment no coronary or intracranial arteries; these rows serve segmentations that
do, such as TotalSegmentator's `coronary_arteries` task or a labeled circle of Willis.
Arterial values describe young adults at about 100 mmHg. Venous values are derived
from published wave speeds as E = 2ρc₀²R/h with an assumed wall h = 0.1R, at about
5 mmHg; veins stiffen sharply at higher pressure. Wall stiffness also rises with age:
an aortic wave speed 1.5 times higher means about 2.25 times the modulus.

To support another segmentation model's vessel, add a row to
`patient_digital_twin/vessels.py`. Its names join the anatomy catalog, so importers
keep the label (for example "Left femoral artery" becomes `femoral_artery_left`):

```python
from patient_digital_twin.vessels import vessel_stiffness

assert vessel_stiffness("femoral_artery_left").young_modulus_kpa == 800.0
```

## 5. Refine, edit, and texture

Raw segmentation meshes often have voxel stair-stepping, disconnected vessel
branches, or fused bowel loops. `PatientWorkflow` wraps export with
checkpointed, resumable refinement:

```text
mesh repair → surface cleanup → optional Blender agent edit → optional TRELLIS.2 texturing → centerlines & export
```

### Surface cleanup

Volume-preserving windowed-sinc smoothing and small-hole filling run on CPU with
the base `pipeline` extra (continuing with `body` from steps 1–3):

```python
from patient_digital_twin import CleanupOptions, PatientWorkflow

cleaned = PatientWorkflow(cleanup=CleanupOptions(hole_radius_mm=2.0)).run(
    body, "cleaned_bundle", format="bundle", vessel_names=["aorta"]
)
```

### Vascular repair and PBR texturing

![Systemic and portal vasculature before repair, after correction, and with PBR textures](docs/images/vessels_3stage.png)

For vessels with gaps or detached branches, `--agent-task repair` (or
`complete`) drives Claude or Codex in Blender against the patient CT directly to
bridge discontinuities, seat branch ostia, and remove ectopic fragments.
`--default-textures` then synthesizes organ-specific PBR materials with
TRELLIS.2 without changing mesh geometry:

```bash
python -m patient_digital_twin \
  --source nvsegment --input ct.nii.gz \
  --bundle-root /path/to/NV-Segment-CTMR/NV-Segment-CTMR \
  --classes aorta subclavian_artery_left iliac_artery_left iliac_artery_right \
  --cleanup --agent-task repair \
  --agent-target aorta subclavian_artery_left iliac_artery_left iliac_artery_right \
  --blender-mode virtual --allow-blender-code \
  --default-textures --format bundle --output ./output/vessels_refined
```

![Close-up comparison of raw vascular segmentation versus reconstructed and textured aortic arch, IVC, and iliac bifurcations](docs/images/vessel_repair_showcase.jpg)

### Organ refinement, completion, and standalone editing

![Close-up comparison of clean and textured organs versus agentic refinement across liver, colon, and small bowel](docs/images/organ_refinement_showcase.jpg)

Use `--agent-task refine` to resolve stair-stepping, cartilage shards, pinched
lumens, and fused small-bowel coils; use `--agent-task complete` with a built-in
HRA or VOXEL-MAN reference (`--anatomy-reference ORGAN=REF`) to reconstruct
missing sections of non-vessel organs. You can also edit an already-exported USD
or bundle with `patient-digital-twin-agent`, or pass the same refinement flags
to `examples/pipeline.py` for local masks:

```bash
# Refine abdominal organs and apply default TRELLIS.2 textures
python -m patient_digital_twin \
  --source nvsegment --input ct.nii.gz \
  --bundle-root /path/to/NV-Segment-CTMR/NV-Segment-CTMR \
  --classes all --cleanup \
  --agent-task refine --agent-target liver colon small_bowel \
  --blender-mode virtual --allow-blender-code \
  --default-textures --format usd --output ./output/abdomen_refined.usdc

# Complete a colon against a built-in anatomical reference
python -m patient_digital_twin \
  --source nvsegment --input ct.nii.gz \
  --bundle-root /path/to/NV-Segment-CTMR/NV-Segment-CTMR \
  --classes colon --cleanup \
  --agent-task complete --anatomy-reference colon=voxel-man-colon-male-15882019 \
  --blender-mode virtual --allow-blender-code \
  --format usd --output ./output/colon_complete.usdc

# Free-form edit on an existing USD or bundle (Claude or Codex)
patient-digital-twin-agent --backend codex --allow-blender-code \
  --input ./output/s0011_aorta/patient_twin.yaml --output ./output/edited \
  'Smooth the liver surface and restore haustral folds on the descending colon.'
```

Install the optional `editing` and `texture` extras and run
`patient-digital-twin setup editing` / `setup texture` first
([backend setup](docs/environment.md)). Because agent editing runs generated
Python inside Blender, it requires `--allow-blender-code` (or
`I4H_ALLOW_BLENDER_CODE=1`) and trusted inputs. Interrupted runs keep their
checkpoint for `patient-digital-twin resume --workspace RUN_DIR`. See
[refinement and agent editing](docs/refinement.md) for all tasks, references,
custom `--texture` overrides, and security details.

## DICOM and reproducible volume artifacts

Install `./patient-digital-twin[dicom]` to read regular single-frame DICOM CT series.
The CLI accepts a DICOM directory (and `--series-uid` when it contains multiple
series), or an existing `volume.yaml`, in place of the NIfTI input below.
DICOM CLI export keeps the acquisition grid in LPS millimeters and KJI array order.

The small `scan_volume` helper is implemented in sensor-simulation (`xray_simulator.scan_volume`) and re-exported here. Use it
explicitly when a consumer needs a chosen frame, units, axes, or voxel spacing.
This separate example requires your own regular CT series in `dicom/` and the
`dicom` extra; s0011 is supplied as NIfTI:

```python
from patient_digital_twin.scan_volume import Conversion, export_ct, replay

recipe = export_ct("dicom/", "ct_artifact", options=Conversion(
    world_frame="RAS", world_unit="m", origin="dicom", array_axes="kji",
    spacing_ijk_mm=None,  # Preserve spacing; a tuple requests resampling.
))
replay(recipe, "dicom/", "reproduced_ct")
```

This writes `volume.npy` in HU plus one `volume.yaml` containing conversion options,
source file hashes, affines, units, output hash, and implementation versions.
Replay verifies the recorded inputs (source file hashes, geometry) and the output hash, which is the
reproducibility criterion. A different installed library version only warns (`Replaying with different
implementation (recorded, current)`) and the replay goes on; the error names the versions if the output
then differs. Irregular slices and enhanced multi-frame
DICOM require an explicit conversion before using this regular-grid reader.

## Start from CT or generate a patient

The CLI runs **NV-Segment** on an input image or **NV-Generate** to produce paired
CT and labels. Both are optional; install only the backend you use:

```bash
uv pip install -e './patient-digital-twin[pipeline,nvsegment]'
# Or:
uv pip install -e './patient-digital-twin[pipeline,nvgenerate]'
```

These extras install inference dependencies, not model source or weights. Provide
an upstream checkout and its model assets; use a CUDA-compatible PyTorch build.
Inference runs through Python imports in the current process by default. See the upstream
[NV-Segment](https://github.com/NVIDIA-Medtech/NV-Segment-CTMR) and
[NV-Generate](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR) setup guides.
As upstream, NV-Generate reads its `datasets/` files from `$MONAI_DATA_DIRECTORY`; set it
to reuse downloaded data, otherwise each run downloads the datasets to a temporary directory.
Runs conditioned on patient demographics (below) need only the model weights.

`NVGenerateImporter` is tested with NV-Generate-CTMR commit `f6362e4`
(`patient_digital_twin.importers.NV_GENERATE_COMMIT`); another checkout still runs but
warns. Check out the tested commit:

```bash
git clone https://github.com/NVIDIA-Medtech/NV-Generate-CTMR
git -C NV-Generate-CTMR checkout f6362e4d0bc572e387f35b522369f0f15b27dade
```

Example: segment the aorta from `s0011/ct.nii.gz` in the
[TotalSegmentator small dataset v201](https://zenodo.org/records/10047263), using
NV-Segment rather than the supplied masks:

```bash
python -m patient_digital_twin \
  --source nvsegment --input patient-digital-twin/examples/data/s0011/ct.nii.gz \
  --bundle-root /path/to/NV-Segment-CTMR/NV-Segment-CTMR \
  --classes aorta \
  --format bundle --output ./output/s0011_aorta

python -m patient_digital_twin \
  --source nvgenerate --source-root /path/to/NV-Generate-CTMR \
  --classes aorta liver --format usd --output ./output/generated.usdc
```

NV-Generate can also generate a patient with given characteristics. Its body-mask
model is conditioned on age (years), sex (`M`/`F`), and BMI (kg/m²) or weight (kg),
not both; it was not trained on height. `--seed` makes a run repeatable:

```bash
python -m patient_digital_twin \
  --source nvgenerate --source-root /path/to/NV-Generate-CTMR \
  --demographics age=62 sex=F bmi=31.5 --seed 7 \
  --classes aorta liver --format usd --output ./output/generated_bmi31.usdc
```

To sample whole cohorts from population distributions and quality-check every twin,
see the [cohort generation tutorial](tutorials/cohort_generation/README.md).

The import API uses the same backends (requires the indicated model checkout and weights):

```python
from patient_digital_twin import NVSegmentImporter, NVGenerateImporter

anatomy = NVSegmentImporter(
    sample / "ct.nii.gz", bundle_root="/path/to/NV-Segment-CTMR/NV-Segment-CTMR"
).to_anatomy_collection(names=["aorta"])

# Alternative: generate paired anatomy and CT, optionally for given characteristics.
generator = NVGenerateImporter(source_root="/path/to/NV-Generate-CTMR",
                               demographics={"age": 62, "sex": "F", "bmi": 31.5}, seed=7)
anatomy = generator.to_anatomy_collection(names=["aorta"])
# Matching source CT: generator.ct_scan (attach with body.attach_scan); labels: generator.label_image.
```

The CLI runs inference in a separate process using the active Python interpreter
(`sys.executable`). Segmentation, agent SDKs, export, and texture generation use
one environment. Direct importer API calls can still run in-process; those calls
serialize upstream working-directory changes. See [backend setup](docs/environment.md)
for dependencies and model downloads.

Use new output paths. Bundle patient IDs are derived automatically from the input
folder (`geometry` for generated anatomy); no `--patient-id` option is needed.
The CLI extracts centerlines for explicitly selected vessels.
NV-Segment accepts 3D `.nii`/`.nii.gz`, DICOM CT, or `volume.yaml`;
`--modality MR` supports geometry-only NIfTI USD.
CLI bundle output requires CT. Named selections require at least one vessel;
`--classes all` is exempt and does not request navigation. Run
`python -m patient_digital_twin --help` for options.

In an installed i4h-workflows checkout:

```bash
./run.sh endoluminal_navigation --mode validate_fluoroscopy --episodes 1 \
  --patient-twin /path/to/output/s0011_aorta/patient_twin.yaml \
  --record verify.hdf5
```

Add `--headless` when no display is available.

## More detail

- [Package architecture](patient_digital_twin/README.md)
- [USD layout and coordinate transforms](docs/usd.md)
- [Example scripts and viewer](examples/README.md)
- [Standalone CT and centerline artifacts](examples/README.md#ct-and-centerline-arrays-only)
- [Refinement and agent editing](docs/refinement.md)
