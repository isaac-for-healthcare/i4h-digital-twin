# Setup a custom operating room

## How to Acquire or Create 3D Models of Operating Rooms

This tutorial covers the essential methods for acquiring or creating 3D models of operating room (OR) assets. These are the key steps:

1. **Define the Asset List.** Identify which OR assets you need. Common assets include:

   * Monitors and anaesthesia machines

 ![Anesthesia machine GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/anesthesiamachine.gif)

     This is a low‑res preview. You can download the original high‑resolution version here:
       [Download high‑res Anesthesia Machine GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/anesthesiamachine_highres.gif)

* Surgical lights

     ![Surgical Lights GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/surgicalLights.gif)

     This is a low‑res preview. You can download the original high‑resolution version here:
       [Download high‑res Surgical Lights GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/surgicalLights_highres.gif)

* Operating tables

     ![Surgical Table GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/surgicalTable.gif)

     This is a low‑res preview. You can download the original high‑resolution version here:
       [Download high‑res Surgical Table GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/surgicalTable_highres.gif)

* Ultrasound machine

     ![Ultrasound Machine GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/ultrasoundusgmachine.gif)

     This is a low‑res preview. You can download the original high‑resolution version here:
       [Download high‑res Ultrasound Machine GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/ultrasoundusgmachine_highres.gif)

1. **Pre-made 3D Assets - Isaac For Healthcare Operating Room**
   Use asset libraries for common OR components, devices, general anatomy, and props ([asset helper](../../sim-ready-assets/sim_ready_assets/README.md))

   **Where to find:**

   * Follow the instructions in [asset helper documentation](../../sim-ready-assets/sim_ready_assets/README.md) to install the assets helper, and then run

         i4h-asset-retrieve --sub-path Props/shared_OR_without_Mark

     to download the assets.

     ![Public OR NVIDIA GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/publicOR.gif)

     This is a low‑res preview. You can download the original high‑resolution version here:
       [Download high‑res Public OR NVIDIA GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/publicOR_highres.gif)

2. **Ways to Acquire more 3D Models**

   1. **Download Existing 3D Models**

      Use professional 3D asset marketplaces such as TurboSquid ([https://www.turbosquid.com/](https://www.turbosquid.com/)), Sketchfab ([https://sketchfab.com/](https://sketchfab.com/)) or CGTrader ([https://www.cgtrader.com/](https://www.cgtrader.com/)). Search for "operating room", "surgical equipment", etc. Many sites offer models in various formats (OBJ, FBX, STL, etc.) for direct use or modification.
      Check public domain or open-license repositories for free models, though quality and detail vary.

   2. **Purchase from Specialized Medical Suppliers**

      Some medical equipment manufacturers offer digital twins or CAD files of their real-world equipment, especially for architectural or training simulation use. i.e.: [https://www.hillrom.com/en/services/construction/design-files/](https://www.hillrom.com/en/services/construction/design-files/)

      **Notes:**

        1. Supported formats: Omniverse supports most CAD formats, e.g. SolidWorks Files (\*.SLDPRT, \*.SLDASM), STL Files (\*.STL), ACIS Files (\*.SAT, \*.SAB), Autodesk Inventor Files (\*.IPT, \*.IAM), Autodesk 3DS Files (\*.3DS), Step/Iges (\*.STEP, \*.IGES), etc

        2. How to convert CAD into OpenUSD using Isaac Sim:
           1. Download the CAD file
           2. Open Isaac Sim (6.2.0, the version i4h v0.10 uses and the version the links in this guide document)
           3. Search the file
           4. Right click on the file, then Convert to USD
           5. The converted USD file appears in the stage; locate originals nearby.
           6. If needed, assign materials/shaders

           **Known issue (NVBug 7145359):** the conversion runs in Isaac Sim's own CAD Converter, which currently fails on some hosts:

           * x86_64: with Isaac Sim 6.0.1 the process exits during conversion with `undefined symbol: _ZN13OdConstStringC1EPKw` in the converter's `libTD_DbCore.so`. With Isaac Sim 6.2.0 a conversion inside the full app's own process, for example from a script that starts `isaacsim.exp.full.kit`, crashes and writes no USD.
             The full app loads two CAD converter extensions, `omni.kit.converter.dgn_core` (DGN files) and `omni.kit.converter.hoops_core` (STEP, SolidWorks and the other formats above). Each ships its own build of the ODA libraries under the same file names (`libTD_Root.so`, `libTD_DbCore.so`, ...). `dgn_core` starts first, so `hoops_core`'s libraries are resolved against `dgn_core`'s copies, which lack symbols they need: loading the libraries in that order outside Isaac Sim gives the 6.0.1 error, and with 6.2.0 the HOOPS library `libA3DLIBS.so` fails to load.
             With the Isaac Sim 6.2.0 pip package on x86, the full app converts a STEP part once the CAD converter bundle (`omni.kit.converter.cad`) is left out, and crashes again when only `dgn_core` is added back. So loading `dgn_core` causes the 6.2.0 crash; that the missing symbols are how it crashes is inferred.
           * DGX Station (GB300), and sometimes DGX Spark, with Isaac Sim 6.0.1: the full app aborts at start with `Cannot calculate frequency: TSC ran backwards`. Isaac Sim 6.2.0 starts and converts on DGX Station.

           These are upstream Isaac Sim / CAD Converter failures; no i4h code runs in this step.

           **x86_64 workaround (scripted conversion):** convert in an Isaac Sim process that never loads `dgn_core`: the default experience of `SimulationApp` with only the HOOPS converter enabled.

           * Scripted: save this as `convert_cad.py` and run `<isaac-sim>/python.sh convert_cad.py part.step part.usd` (in a pip-installed Isaac Sim, `python convert_cad.py part.step part.usd`). It prints the output path and the converter status. Checked with the Isaac Sim 6.2.0 pip package on x86: it converts a STEP part with `error_code=0` where the full app crashes, and exits with 1 for a missing input file and when the time limit runs out. The limit is 10 minutes (`TIMEOUT_S`); raise it for large assemblies.
             For DGN (\*.DGN) files, use `dgn_core` in place of `hoops_core` (both places); this has not been tried (no DGN sample at hand).

             <!-- markdownlint-disable-next-line MD046 -->
             ```python
             import asyncio
             import sys
             import time

             from isaacsim import SimulationApp

             TIMEOUT_S = 600  # Raise for large assemblies.

             # The default experience (isaacsim.exp.base.python.kit) does not load the CAD converter bundle.
             app = SimulationApp({"headless": True})

             import omni.kit.app

             omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.kit.converter.hoops_core", True)
             from omni.kit.converter.hoops_core import get_instance

             task = asyncio.ensure_future(get_instance().create_converter_task(sys.argv[1], sys.argv[2], {}))
             deadline = time.monotonic() + TIMEOUT_S
             while not task.done() and time.monotonic() < deadline:
                 app.update()
             code = 1
             if not task.done():
                 print(f"conversion did not finish within {TIMEOUT_S} s", file=sys.stderr)
             else:
                 try:
                     output, status = task.result()
                     print(output, status)
                     code = 0 if output and status.error_code == 0 else 1
                 except Exception as exc:
                     print(f"conversion failed: {exc!r}", file=sys.stderr)
             app.close(exit_code=code)
             sys.exit(code)
             ```

           * GUI: in Isaac Sim 6.2.0, Convert to USD does not convert in the app's own process. It starts a separate `<isaac-sim>/kit/kit` process that enables only the converter's core extension (`hoops_core` for the formats above), so `dgn_core` is not loaded there. On a standalone (zip) install, steps 3-6 in the full app may therefore work as written; this has not been tried. If they fail, try the base app with only the HOOPS converter, `<isaac-sim>/kit/kit <isaac-sim>/apps/isaacsim.exp.base.kit --enable omni.kit.converter.hoops` (also untried).
             A pip-installed Isaac Sim has no `kit` executable, so there Convert to USD writes no USD in any app: the converter raises `FileNotFoundError: .../isaacsim/kit/kit` (checked with the Isaac Sim 6.2.0 pip package on x86). Use the script instead.

           Remove this note once Isaac Sim ships converter extensions that can be loaded together.

           ![Export CAD model GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/export_CAD_model.gif)

           This is a low‑res preview. You can download the original high‑resolution version here:
             [Download high‑res Export CAD model GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/export_CAD_model_highres.gif)

      **Further learning:** CAD converter extension: [https://docs.omniverse.nvidia.com/extensions/latest/ext_cad-converter.html](https://docs.omniverse.nvidia.com/extensions/latest/ext_cad-converter.html)

3. **Create Custom 3D Models using 3D Modeling Software:**

   Use tools like Blender (free/open-source), Autodesk 3ds Max, Maya, or Cinema 4D.
   Gather as many reference images, blueprints, or dimensions of the assets as possible.
   Model each asset to scale for realistic simulation or visualization.
   Texture and shade assets to closely match real-world appearance.
   Further information: [https://youtu.be/EsufneMOvWA?si=TQNgdZHrarUMdPuq](https://youtu.be/EsufneMOvWA?si=TQNgdZHrarUMdPuq)

4. **Photogrammetry or 3D Scanning**

   If you have physical access to OR assets, consider capturing them via photogrammetry (taking multiple photos from all angles, then using software like RealityCapture or Agisoft Metashape to generate a 3D mesh) or using a 3D scanner for fast, high-detail models.

   **Steps:**

     * **Capture imagery**
       Use a camera (even a phone). Take 40–100+ overlapping, sharp photos all around the object/environment, ensuring each photo overlaps the next by at least 60–80%. Walk around the object, keeping the camera at similar height, then repeat higher or lower, to get all surfaces (including top, sides, back).
       Lighting and sharpness matter; avoid motion blur.
     * **Process with photogrammetry software**
       Recommended tools: Meshroom, RealityCapture, Metashape, or COLMAP.
       Meshroom workflow:
         Load images; start the pipeline. Structure-from-Motion estimates camera pose and a sparse point cloud. Multi-View Stereo (MVS) generates a dense mesh; results are OBJ file with MTL and textures.
         COLMAP/Metashape: similar workflow; camera calibration → feature matching → dense reconstruction.
     * **File Formats and Optimization**
       Export models in commonly supported game/visualization formats (e.g., FBX, OBJ, GLTF).
       Optimize for polygon count and texture size based on your target platform (e.g., real-time VR, architectural render, etc.).
       Meshroom and others output .OBJ, .FBX, .PLY, or .USD files suitable for use in Omniverse. Clean up mesh in Blender or similar if needed.

       **Further info:** [Photogrammetry - 3D scan with just your phone/camera](https://youtu.be/ye-C-OOFsX8?si=MGom5GSgUnfeVuuE)

5. **Licensing and Permissions**

   Ensure you have commercial rights for any downloaded or purchased assets if you plan to use them in commercial applications.
   If using patient-specific or proprietary equipment, check legal or contractual restrictions.

---

## Rigging Robots in Isaac Sim: Steps, Tools, and Verification

Rigging in Isaac Sim is the process of transforming a static 3D model (geometry/CAD files) of a robot into a fully articulated system that can be controlled and simulated physically. This involves defining its moving parts, the joints that connect them, and their physical properties so it can be driven by Isaac Sim's APIs. This is fundamentally different from avatar rigging for animation, which focuses on creating a visual skeleton for mesh deformation and lifelike movement – not physical interactions. Robot rigging prioritizes realism in dynamics, using articulations and a physics engine, while avatar rigging uses skeletons and animation retargeting to achieve believable visuals, usually for games or cinematic purposes.

This tutorial provides a quick overview of robot rigging for simulation – not avatar rigging – so all guidance centers around physics-driven articulation, control and verification.

## The Rigging Process: Key Steps

The core workflow for rigging a robot in Isaac Sim involves several critical steps, from organizing the model's structure to defining its physical behavior.

1. **Hierarchy Organization**

   Before any physics properties are added, the robot's components must be logically grouped. All parts that move together as a single rigid link (e.g., the main chassis of a forklift) are placed under a single parent prim, typically an XForm. This creates a parent-child hierarchy that dictates how parts are connected and move relative to one another.

   [Tutorial 2: Assemble a Simple Robot](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_intro_assemble_robot.html#tutorial-2-assemble-a-simple-robot)

2. **Collision Mesh Assignment**

   To prevent the robot from passing through itself or other objects, each moving part needs a collision mesh. Isaac Sim offers several methods for creating these physics representations:
   **Convex Hull/Decomposition:** These are common approximations for complex shapes, creating a simplified physical boundary around the mesh.
   **Primitive Shapes:** For parts like wheels, using simple shapes like cylinders for the collider ensures smooth rolling motion, avoiding bumps that can arise from complex mesh colliders.
   [Tutorial 3: Articulate a Basic Robot](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_gui_simple_robot.html#tutorial-3-articulate-a-basic-robot)

3. **Joint and Drive Creation**

   This is the central part of rigging, where motion constraints are defined:
   1. **Joints:** Physics joints are created between different parts of the hierarchy to define how they can move relative to each other. Common types include Revolute Joints for rotational motion (like wheels or arm joints) and Prismatic Joints for linear motion (like a forklift's lift).
   2. **Drives:** To control the joints, a drive is added. Angular Drives control revolute joints, and Linear Drives control prismatic joints. Here, you set key parameters like Stiffness and Damping, which determine how the joint responds to forces and commands.

4. **Articulation Root**
   Finally, the entire assembly of links and joints is defined as a single entity by adding an Articulation Root to the robot's base prim. This tells the physics engine to treat the robot as a single articulated system, which is more efficient to solve and essential for stable simulation. It also allows you to disable self-collisions among the robot's parts if needed.

   ![Articulation Root GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/articulation_root.gif)

   This is a low‑res preview. You can download the original high‑resolution version here:
     [Download high‑res Articulation Root GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/articulation_root_highres.gif)

5. **Verification Tools and Extensions**

   Isaac Sim provides specialized extensions and built-in tools to assist with and verify the rigging process.

   **[Gain Tuner](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup/ext_isaacsim_robot_setup_gain_tuner.html):** built-in tool for tuning and testing joint gains; accessible via Tools > Robotics > Asset Editors > Gain Tuner; run sinusoidal and step tests per joint or sequences.

   ![Gain Tuner GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/gain_tuner.gif)

   This is a low‑res preview. You can download the original high‑resolution version here:
     [Download high‑res Gain Tuner GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/gain_tuner_highres.gif)

   **Physics debugging/inspection:** Use Physics Inspector and related Isaac Sim diagnostics to confirm joints, limits, masses, and drive responses.

   ![Physics Inspector GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/physics_inspector.gif)

   This is a low‑res preview. You can download the original high‑resolution version here:
     [Download high‑res Physics Inspector GIF](https://developer.download.nvidia.com/assets/Clara/i4h/operating_room/physics_inspector_highres.gif)

**References:**

* [Tutorial 2: Assemble a Simple Robot](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_intro_assemble_robot.html#tutorial-2-assemble-a-simple-robot)
* [Tutorial 3: Articulate a Basic Robot](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_gui_simple_robot.html#tutorial-3-articulate-a-basic-robot)
* [Tutorial 13: Rigging a Legged Robot for a Locomotion Policy](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_rig_legged_robot.html#tutorial-13-rigging-a-legged-robot-for-a-locomotion-policy)
* [Rigging a Legged Robot](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_rig_legged_robot.html)
