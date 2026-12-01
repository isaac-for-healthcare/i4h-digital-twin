# Patient Digital Twin architecture

`patient_digital_twin` turns medical imaging into named anatomy meshes, optional
vessel centerlines, and exports for simulation. This page explains the key classes,
which module owns each one, and how data flows between them. For a runnable
walkthrough see the [quickstart](../README.md); for the exported USD layout see the
[USD guide](usd.md).

## Modules

| Module | Owns | Depends on |
| --- | --- | --- |
| [`anatomy.py`](../patient_digital_twin/anatomy.py) | `Kind`, `System`, `CATALOG`, `canonical_name`, `MeshGeometry`, `AnatomicalStructure`, `AnatomyCollection` | `geometry`, `vessels` |
| [`body.py`](../patient_digital_twin/body.py) | `HumanBody`, `ImagingVolume` | `anatomy`, `geometry`, `scan_volume` (and `export` on demand) |
| [`importers.py`](../patient_digital_twin/importers.py) | `SegmentationImporter`, `NVSegmentImporter`, `NVGenerateImporter`, `SimpleImporter` | `anatomy`, `geometry`, `scan_volume` |
| [`geometry.py`](../patient_digital_twin/geometry.py) | `CenterlineGraph`, transforms, `mask_to_mesh`, `voxelize_mesh`, centerline extraction | NumPy, scikit-image, SciPy, VTK (lazy) |
| [`export.py`](../patient_digital_twin/export.py) | `export_to_usd`, `export_patient_twin`, `write_artifacts`, `vessel_regions`, and `vessel_label_volume` / `write_vessel_artifacts` (shared with the asset editor) | `geometry`, `quality`, `vessels`, OpenUSD (lazy) |
| [`vessels.py`](../patient_digital_twin/vessels.py) | `VESSEL_STIFFNESS`, `TERRITORY_STIFFNESS`, `vessel_stiffness`, `circulation`, `SOURCES` | none |
| [`quality.py`](../patient_digital_twin/quality.py) | `repair_mesh`, `bridge_label_gaps`, `repair` (the pre-export quality check) | NumPy, SciPy |
| [`scan_volume.py`](../patient_digital_twin/scan_volume.py) | `ScanVolume`, `Conversion`, NIfTI/DICOM readers, `export_ct`, `replay` | NumPy, PyYAML, nibabel/SimpleITK (lazy) |
| [`__main__.py`](../patient_digital_twin/__main__.py) | `run_pipeline`, the `python -m patient_digital_twin` CLI | `importers`, `body`, `scan_volume` |
| [`workflow.py`](../patient_digital_twin/workflow.py) | `PatientWorkflow`: mesh repair, cleanup, optional agent edit and texturing around the exporters, resumable from a checkpoint | `quality`, `surface`, `texturing`, `agent`, `export` |
| [`surface.py`](../patient_digital_twin/surface.py) | `CleanupOptions`, `prepare_surface` | `geometry`, VTK and trimesh (lazy) |
| [`references.py`](../patient_digital_twin/references.py) | Anatomy reference catalog and local GLB resolution: `resolve_references`, `load_references` | `anatomy`, reference downloads |
| [`texturing/`](../patient_digital_twin/texturing/__init__.py) | `TextureReference` tiles, `texture_mesh`, and the TRELLIS.2 worker process | `anatomy`, `geometry` |
| [`agent/`](../patient_digital_twin/agent/__init__.py) | `AgentOptions` and `SessionOptions`; `session` runs one Blender session, `backends` the Claude/Codex loop, `assets` the USD handoff, `completion` reference/CT prep and geometry checks, `prompts` agent instructions, `runtime` the Blender process | `references`, OpenUSD, MCP and agent SDKs (lazy) |
| [`setup.py`](../patient_digital_twin/setup.py) | `patient-digital-twin setup editing` and `setup texture` | `agent.runtime`, `_texture_setup` |

`scan_volume.py` re-exports `xray_simulator.scan_volume`; edit the implementation in sensor-simulation.
Heavy optional dependencies (OpenUSD, VTK, MONAI/PyTorch, SimpleITK, trimesh) are imported
only inside the functions that need them, so `import patient_digital_twin` stays light.

See [refinement and agent editing](refinement.md) for surface cleanup, texturing, and
Blender MCP editing with Claude or Codex.

## Key classes

```mermaid
classDiagram
    direction LR
    class HumanBody {
        anatomy: AnatomyCollection
        imaging: ImagingVolume | None
        attach_scan(scan)
        attach_imaging(volume, voxel_to_imaging)
        extract_topology(names, spacing_m)
        export_to_usd(path)
        export_patient_twin(output, vessel_names, ct_exterior)
    }
    class AnatomyCollection {
        structures: dict[str, AnatomicalStructure]
        body_to_imaging: 4x4 | None
        select(kind, system, include_empty)
        set_enabled / set_system_enabled / set_structure_enabled
    }
    class AnatomicalStructure {
        name: str
        kind: Kind
        mesh: MeshGeometry
        local_to_body: 4x4
        local_to_world: 4x4
        enabled: bool
        centerline: CenterlineGraph | None
        vertices / faces / body_vertices / world_vertices
    }
    class MeshGeometry {
        vertices: (N, 3) local meters
        faces: (F, 3)
    }
    class CenterlineGraph {
        points: (N, 3)
        radii: (N,)
        edges: (E, 2)
    }
    class ImagingVolume {
        scan: ScanVolume
        body_to_imaging: rigid 4x4
        volume / voxel_to_imaging
    }
    class ScanVolume {
        values: native HU array
        metadata: axes, frame, unit, affine, provenance
        save(folder)
    }
    HumanBody "1" o-- "1" AnatomyCollection
    HumanBody "1" o-- "0..1" ImagingVolume
    AnatomyCollection "1" o-- "*" AnatomicalStructure
    AnatomicalStructure "1" *-- "1" MeshGeometry
    AnatomicalStructure "1" o-- "0..1" CenterlineGraph
    ImagingVolume "1" o-- "1" ScanVolume
```

- **`AnatomicalStructure`** is one organ, vessel, bone, or other labeled structure. Its
  mesh is stored in a *local* frame centered on the structure, in meters.
  `local_to_body` is where the importer placed it in the shared body frame;
  `local_to_world` is its current pose, which applications may change. Setting
  `enabled = False` hides the public `vertices`/`faces` without deleting `mesh`.
- **`AnatomyCollection`** owns structures by canonical name and remembers where they came
  from: `body_to_imaging` (body frame to the source image's RAS meters). Vessel masks on
  the CT grid are rebuilt from the meshes at export.
  The `CATALOG` assigns each canonical name a `Kind` and its `System` memberships,
  which drive `select` and `set_system_enabled`.
- **`HumanBody`** is the object applications use. It holds the anatomy and, once CT is
  attached, an `ImagingVolume` (a native `ScanVolume` plus the rigid registration).
  It computes centerlines and delegates writing to `export.py`.
- **Importers** are constructed with their inputs and expose a single
  `to_anatomy_collection()` method; they do not hold on to the result.

## Data flow

```mermaid
flowchart LR
    subgraph Inputs
        L["Labeled NIfTI / mask directory / label array"]
        CT["CT or MR (NIfTI, DICOM, volume.yaml)"]
        M["STL / OBJ meshes"]
    end
    L --> SI["SegmentationImporter"]
    CT --> NS["NVSegmentImporter"] --> SA["segmentation_anatomy"] --> SI
    NG["NVGenerateImporter"] --> SA
    NG -. "ct_scan" .-> SV
    M --> SM["SimpleImporter"]
    SI -- "mask_to_mesh + full affine" --> AC["AnatomyCollection"]
    SM --> AC
    AC --> HB["HumanBody"]
    CT --> SV["ScanVolume (scan_volume.from_nifti / from_dicom)"] -- "attach_scan" --> HB
    HB -- "extract_topology: voxelize_mesh + skeletonize" --> CL["CenterlineGraph per vessel"]
    CL --> HB
    HB -- "export_to_usd" --> USD["Standalone .usd/.usda/.usdc"]
    HB -- "export_patient_twin" --> B["Bundle: patient_twin.yaml, patient_anatomy.usdc, volume.npy/.yaml, vessel_mask.npy, centerline_*.npy, vessel_regions.yaml"]
```

1. **Import.** `SegmentationImporter` meshes each present label with marching cubes in
   voxel coordinates, applies the image's full voxel-to-world affine (orientation, shear,
   reflection, and units), centers each mesh in a local frame, and records a rigid
   `body_to_imaging`. The NV importers run their model, then hand the label NIfTI to
   `segmentation_anatomy`, which uses the same path. `NVGenerateImporter` passes optional
   patient `demographics` (age, sex, BMI or weight), a fixed `seed`, and the output grid
   to upstream inference, and keeps the paired `ct_scan` and `label_image`; it is tested
   against upstream `NV_GENERATE_COMMIT`. `SimpleImporter` loads meshes as-is.
2. **Attach CT (optional).** `attach_scan` keeps the scan's native array order, frame
   (RAS or LPS), and units; attachment does not resample. Explicit scan-volume conversion can request resampling.
3. **Topology (optional).** `extract_topology` voxelizes each vessel/airway mesh on a
   grid in its local frame and skeletonizes it, storing a `CenterlineGraph` on the
   structure.
4. **Export.** Both exporters first run the quality check (`quality.repair`: simple mesh
   errors and stray islands). `export_to_usd` writes the current pose plus embedded HU. `export_patient_twin`
   writes anatomy in the scan's physical frame and, for `vessel_names`, rasterizes those
   vessel meshes, as placed in the USD, onto the CT grid, bridges small gaps between vessels
   of one circulation (`quality.bridge_label_gaps`), and
   writes navigation centerline arrays in scan units. Each vessel is one physics region:
   `centerline_regions.npy` labels every edge, and `vessel_regions.yaml` maps region IDs to
   vessels with their default Young's modulus and arterial territory from `vessels.py`.
   The twin sets these values; i4h-physics-simulation consumes the sidecar.

The CLI (`__main__.run_pipeline`) chains these steps for NV-Segment and NV-Generate:
import only the requested classes, attach the CT, extract missing vessel centerlines,
then export USD or a bundle.

## Coordinate frames

| Frame | Used by | Units |
| --- | --- | --- |
| Structure local | `mesh.vertices`, `centerline` | meters |
| Body | `body_vertices` (via `local_to_body`) | meters |
| World (display pose) | `world_vertices` (via `local_to_world`) | meters |
| Imaging RAS | `body_to_imaging`, `ImagingVolume.voxel_to_imaging` | meters |
| Scan | `ScanVolume.ijk_to_world`, bundle geometry and arrays | the scan's declared unit (RAS or LPS) |

Grids and masks are indexed ZYX (KJI); points are XYZ row vectors.
