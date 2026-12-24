# Ray Tracer from Scratch

CSSD 315 Computer Graphics, Brief 19: a group project by eight members.

A ray tracer written in Python and NumPy. It renders spheres, planes and OBJ triangle meshes with Phong lighting, hard shadows from several lights, mirror reflection, glass refraction, anti-aliasing and BVH acceleration.

![Demo render](render.png)

---

## Contents

1. [Quick start](#quick-start)
2. [Setup](#setup)
3. [Running the renderer](#running-the-renderer)
4. [Running the tests](#running-the-tests)
5. [Project structure](#project-structure)
6. [Shared conventions and interfaces](#shared-conventions-and-interfaces)
7. [Features and evidence](#features-and-evidence)
8. [Contributing](#contributing)

---

## Quick start

On Linux or macOS (Windows commands are under [Setup](#setup)):

```bash
git clone https://github.com/Oware-Ebenezer/ray_tracer_from_scratch.git
cd ray_tracer_from_scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                       # check everything works
python main.py                         # demo scene -> render.png
python render_final.py --preview       # final scene, quick look -> renders/preview.png
```

Open the PNG with any image viewer. Next time, only `cd` into the folder and run `source .venv/bin/activate` before the commands.

---

## Setup

Requires **Python 3.10+**.

Create a virtual environment so the project's packages don't mix with your system Python. On Ubuntu/Debian, `pip install` outside a virtual environment fails with `externally-managed-environment`.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Ubuntu, if `python3 -m venv` fails with "ensurepip is not available", first run `sudo apt install python3-venv` (or `python3.X-venv` for your Python version).

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python.exe` directly.

Activate the environment every time you open a new terminal. `.venv/` is in `.gitignore`; never commit it.

**FFmpeg (only for the animation video).** `animate.py` uses FFmpeg to join the frames into an MP4. Install it with `sudo apt install ffmpeg` (Ubuntu/Debian), `brew install ffmpeg` (macOS) or `winget install ffmpeg` (Windows). Everything else runs without it.

---

## Running the renderer

All commands are run from the project root.

```bash
python main.py                                     # 320x240, regular 2x2 supersampling -> render.png
python main.py --sampling none                     # one ray per pixel (fastest)
python main.py --sampling jittered --samples 9     # jittered 3x3 supersampling
python main.py --max-depth 0                       # Phong only, no reflection/refraction bounces
python main.py --obj path/to/model.obj             # add an OBJ mesh to the scene
python main.py --compare                           # also write the 5 lighting-breakdown renders
python main.py --width 1280 --height 720 --output final.png
python main.py --workers 4                         # render on 4 CPU cores
```

Run `python main.py --help` for every option.

### Final scene: "Afternoon on the Kitchen Table"

A Ghanaian still life built to show every required feature together (`scenes/final_scene.py`):

| Object | Built from | Demonstrates |
|---|---|---|
| Wooden table, mud-plaster wall | 2 planes | Plane intersection, hard shadows |
| Calabash, oranges, kola nuts | Spheres | Phong diffuse + specular |
| Polished brass ball (like Akan brass goldweights) | Sphere, `reflectivity=0.75` | Recursive mirror reflection |
| Glass ball | Sphere, `transparency=0.92`, `refractive_index=1.5` | Refraction, Fresnel, total internal reflection |
| Djembe drum | `assets/djembe.obj`, 192 triangles | OBJ mesh, Möller–Trumbore, BVH |
| Window sun, cool fill, back light | 3 point lights | Several lights and shadows |

```bash
python render_final.py --preview       # 320x180 quick look -> renders/preview.png
python render_final.py                 # 1280x720, 4 samples/pixel -> renders/final_1280x720.png
python animate.py                      # 48 frames, 640x360 -> renders/animation/ + renders/animation.mp4
```

The animation orbits the camera from −20° to +20° around the table, so the reflections and the refracted image change. Frames that already exist are skipped, so a stopped run can be restarted. `--start`/`--end` split the frames between machines (e.g. Colab). FFmpeg joins the frames into the video.

**Class activity:** classmates choose colours and materials with `--set` and see a preview in under a minute:

```bash
python render_final.py --preview --set orange.base_color=0.2,0.7,0.2 --set wall.base_color=0.3,0.5,0.8
python render_final.py --preview --set calabash.reflectivity=0.6
```

Material names and fields are listed in `MATERIALS` in `scenes/final_scene.py`.

**Your photo on the wall:** `--photo` hangs any image in a wooden frame on the back wall. The photo is texture-mapped with bilinear filtering, lit by the three lights, and seen in the brass ball and the polished table:

```bash
python render_final.py --preview --photo my_photo.jpg
python render_final.py --preview --photo my_photo.jpg --set photo.specular=0.6 --set frame.base_color=0.8,0.7,0.2
```

**From a phone:** run `python phone_upload.py`, then open the link it prints on a phone on the same Wi-Fi. Pick or take a photo, choose Quick (320×180, about 1 minute) or Sharper (640×360, about 3 minutes), and the page shows the render when it is ready, with a link to save it.
- The link contains a random key, so only people you show it to can upload.
- The server is only reachable on the local network while it runs; stop it with Ctrl+C.
- Photos are shrunk and re-saved without their metadata (such as GPS location) in `renders/phone/`, which Git ignores.
- `pip install qrcode` makes it print a QR code as well as the link.
- If the phone can't connect, the laptop's firewall may be blocking the port, for example `sudo ufw allow 8000/tcp` on Ubuntu.

The djembe mesh was made by the group: `python tools/make_djembe.py` regenerates `assets/djembe.obj` by spinning the drum's outline around the Y axis. No third-party assets are used.

**Render time:** rendering is pure Python. `--workers` (default: all CPU threads for `render_final.py` and `animate.py`, 1 for `main.py`) renders rows in parallel processes and gives the same image for any worker count. Measured on a 2-core/4-thread Intel i3-6006U:

| Render | Time |
|---|---|
| Final scene 160×90, 1 sample/pixel, 1 worker | 21.4 s |
| Final scene 160×90, 1 sample/pixel, 4 workers | 11.7 s |
| Final scene preview 320×180, 1 sample/pixel, 4 workers | ~50 s |
| Final scene 1280×720, 4 samples/pixel, 4 workers | 47 min (2838 s) |
| 48-frame animation 640×360, 1 sample/pixel, 4 workers | 2 h 13 min (7994 s, ~2.5 min/frame) |

Iterate at low resolution, and use Google Colab or a faster machine for the final renders if needed.

### Other scripts

| Script | What it does | Output |
|---|---|---|
| `render_final.py` | Final scene; `--preview` for a quick look, `--set` to restyle materials | `renders/final_<W>x<H>.png`, `renders/preview.png` |
| `animate.py` | 48-frame camera orbit of the final scene, then MP4 with FFmpeg | `renders/animation/frame_*.png`, `renders/animation.mp4` |
| `tools/make_djembe.py` | Regenerates the djembe drum mesh | `assets/djembe.obj` |
| `phone_upload.py` | Web page for phones: upload a photo, get the scene rendered with it on the wall | `renders/phone/` |
| `camera_check.py` | Prints camera basis vectors and sample pixel rays | terminal |
| `reflection_demo.py` | Mirror + glass spheres at several max depths (`--depths 0 1 5`) | `reflection_depth_*.png`, `reflection_comparison.png` |
| `sampling_comparison.py` | Renders and times none / regular / jittered sampling on the same scene | `sampling_results/` (images + CSV) |
| `benchmark_bvh.py` | Times brute force vs. BVH on 600 spheres × 1000 rays | `benchmark_results.csv` |
| `plot_bvh_results.py` | Plots the benchmark CSV | `bvh_execution_time.png`, `bvh_primitive_tests.png`, `bvh_speedup.png` |

---

## Running the tests

Either runner finds all 157 tests:

```bash
python -m pytest
python -m unittest discover
```

Run a single file with, for example, `python -m pytest test_camera.py -v`.

Run the full suite after every merge into `main`.

---

## Project structure

```
ray_tracer_from_scratch/
├── main.py                    # Demo scene used by the lighting/sampling evidence
├── render_final.py            # Final 1280x720 scene render                 (Member 8)
├── animate.py                 # 48-frame animation + MP4                    (Member 8)
├── phone_upload.py            # Phone photo upload page for the class activity (Member 8)
├── scenes/final_scene.py      # Final scene objects, materials, lights, camera (Member 8)
├── assets/djembe.obj          # Drum mesh made by the group
├── tools/make_djembe.py       # Generates assets/djembe.obj
├── renders/                   # Final render and animation output
├── ray_tracer/                # The renderer package
│   ├── vectors.py             # vec(), normalize()
│   ├── ray.py                 # Ray(origin, direction), ray.at(t)
│   ├── camera.py              # Camera, primary ray generation           (Member 1)
│   ├── geometry/
│   │   ├── sphere.py          # Sphere + the shared HitRecord class      (Member 2)
│   │   ├── plane.py           # Infinite plane                           (Member 2)
│   │   └── picture.py         # ImageTexture + framed PicturePanel       (Member 8)
│   ├── triangle.py            # Möller–Trumbore triangle                 (Member 3)
│   ├── obj_loader.py          # OBJ file -> list of Triangle             (Member 3)
│   ├── materials.py           # Material, PointLight                     (Member 4)
│   ├── lighting.py            # Phong shading, shadow rays               (Member 4)
│   ├── recursive.py           # trace_ray(): reflection, refraction      (Member 5)
│   ├── sampling.py            # Regular / jittered supersampling         (Member 6)
│   ├── acceleration/          # AABB, BVH, SceneAccelerator              (Member 7)
│   └── renderer.py            # render(): the one render loop, parallel   (Member 8)
├── test_*.py                  # Tests (more live next to their modules in ray_tracer/)
├── reflection_demo.py, sampling_comparison.py, benchmark_bvh.py, plot_bvh_results.py, camera_check.py
├── render*.png, bvh_*.png     # Evidence renders and benchmark charts
├── INTEGRATION.md             # Detailed camera hand-off notes
└── requirements.txt
```

---

## Shared conventions and interfaces

Every module follows these agreements (section 4 of the group work plan). Discuss changes with the group first, then update this section.

### Vectors, colours and coordinates

| Item | Convention |
|---|---|
| Vectors | NumPy `float` arrays of shape `(3,)`. Build with `vec(x, y, z)`; normalise with `normalize(v)` (raises on a zero vector). |
| Colours | RGB NumPy arrays of shape `(3,)`, each channel in **0.0–1.0**. Converted to 0–255 only when saving a PNG. |
| World axes | Right-handed. **+Y is up.** The default camera looks down **−Z**. |
| Image axes | Pixel `(0, 0)` is the **top-left**. x increases to the right and y increases downward. |
| Triangle winding | Counter-clockwise `v0 → v1 → v2` seen from the front. The outward normal is `normalize((v1 − v0) × (v2 − v0))`. |

### Ray (`ray_tracer/ray.py`)

```python
Ray(origin: np.ndarray, direction: np.ndarray)
ray.at(t)  # -> origin + t * direction
```

`direction` should be unit length. The camera and all secondary rays normalise it.

### HitRecord (`ray_tracer/geometry/sphere.py`)

Every `hit()` method returns a `HitRecord` for a hit and **`None` for a miss**.

| Field | Meaning |
|---|---|
| `t` | Distance along the ray to the hit |
| `point` | World-space hit position |
| `normal` | Unit normal, **always facing against the incoming ray** |
| `front_face` | `True` if the ray hit the outside, `False` if it hit from inside |
| `material` | The hit object's `Material` |
| `barycentric` | `(1 − u − v, u, v)` weights of `v0, v1, v2` for triangles, otherwise `None` |

Build one with `HitRecord.from_ray(ray, t, outward_normal, material)`, which sets `front_face` and flips the normal for you.

### Geometry objects

Every scene object provides:

```python
obj.hit(ray, t_min=1e-4, t_max=np.inf) -> HitRecord | None
obj.bounding_box() -> AABB        # optional: objects without it (e.g. Plane) skip the BVH
```

### Material and lights (`ray_tracer/materials.py`)

```python
Material(base_color=(1, 1, 1), ambient=0.1, diffuse=0.7, specular=0.2, shininess=32.0,
         reflectivity=0.0, transparency=0.0, refractive_index=1.0)
PointLight(position, color=(1, 1, 1), intensity=1.0)
```

A mirror has `reflectivity > 0`. Glass has `transparency > 0` and `refractive_index` set (e.g. 1.5). The local Phong colour is weighted by `1 − reflectivity − transparency`.

### Renderer functions

```python
camera = Camera(width, height, vertical_fov_degrees, position, target, world_up=(0, 1, 0))
camera.generate_pixel_ray(x, y)          # ray through the centre of integer pixel (x, y)
camera.generate_ray(fx, fy)              # ray through any sub-pixel position (used by sampling)

scene = SceneAccelerator(objects)        # build the BVH once, pass it wherever a list is accepted
trace_ray(ray, scene, lights, depth=0, max_depth=5, background=...) -> RGB
sample_pixel(camera, x, y, trace_function, sample_count=4, method="regular") -> RGB
render(camera, scene, lights, sampling="regular", samples=4, seed=0,
       background=..., workers=1) -> (H, W, 3) image       # ray_tracer/renderer.py
save_png(image, path)
```

Every script renders through `ray_tracer/renderer.py` (`main.py`, `sampling_comparison.py`, `render_final.py`, `animate.py`), so there is one render loop. Jittered sampling uses a random generator seeded from `(seed, row)`, so images are reproducible and identical for any `workers` value.

`trace_ray`, `is_in_shadow` and `closest_hit` accept a plain list of objects **or** a `SceneAccelerator`, so acceleration can be switched off for comparisons.

### Numerical tolerances

| Constant | Value | Where | Purpose |
|---|---|---|---|
| `DEFAULT_T_MIN` | `1e-4` | `geometry/sphere.py` | Smallest accepted hit distance |
| `SHADOW_BIAS` | `1e-4` | `lighting.py` | Shadow-ray origin offset along the normal |
| `SECONDARY_BIAS` | `1e-4` | `recursive.py` | Reflection/refraction ray origin offset |
| `PARALLEL_EPSILON` | `1e-8` | `geometry/plane.py` | Ray treated as parallel to a plane |
| `DEFAULT_MAX_DEPTH` | `5` | `recursive.py` | Maximum reflection/refraction bounces |
| `DEFAULT_SAMPLE_COUNT` | `4` | `sampling.py` | Samples per pixel (must be a perfect square) |

Reuse these constants rather than adding new tolerances.

---

## Features and evidence

| Required feature | Module | Evidence |
|---|---|---|
| Camera, FOV, aspect ratio, one ray per pixel | `camera.py` | `test_camera.py`, `camera_check.py` |
| Sphere and plane intersection | `geometry/` | `geometry/test_sphere.py`, `geometry/test_plane.py` |
| Möller–Trumbore triangles, OBJ meshes | `triangle.py`, `obj_loader.py` | `test_triangle.py`, `test_obj_loader.py` |
| Phong lighting, shadow rays, several lights | `lighting.py`, `materials.py` | `test_lighting.py`, `render_1_ambient.png` … `render_5_phong_with_shadows.png`, `renders/lighting_breakdown.png` |
| Recursive reflection and refraction with max depth | `recursive.py` | `test_recursive.py`, `reflection_demo.py`, `renders/reflection_comparison.png` |
| Regular and jittered supersampling with timings | `sampling.py` | `test_sampling.py`, `sampling_comparison.py`, `renders/sampling_comparison.png`, `renders/sampling_timings.csv` |
| BVH acceleration with measured speed-up | `acceleration/` | `acceleration/test_*.py`, `benchmark_results.csv`, `bvh_*.png` |
| Final 1280×720 scene and 48-frame animation | `scenes/final_scene.py`, `render_final.py`, `animate.py` | `test_final_scene.py`, `test_renderer.py`, `renders/` |
| Photo texture on the wall, uploaded from a phone | `geometry/picture.py`, `phone_upload.py` | `test_picture.py`, `test_phone_upload.py` |
| 2-minute demo video | — | `renders/demo_video.mp4`, narration in `docs/demo_video_script.md` |

**BVH result:** on 600 spheres × 1000 rays the BVH averaged **0.21 s vs 3.08 s** brute force, a **14.6× speed-up**. It ran 7,784 primitive tests instead of 600,000 (`benchmark_results.csv`).

---

## Contributing

1. Never commit straight to `main`. Create a feature branch:
   ```bash
   git switch main && git pull
   git switch -c feature/<short-name>
   ```
2. Commit often with clear messages. Every member needs visible commits.
3. Run `python -m pytest` before you push.
4. Push and open a pull request into `main`. Member 8 reviews and merges.
5. Don't edit another member's module without asking them first. If a shared interface must change, update the **Shared conventions** section in the same pull request.
6. Don't commit `.venv/`, `__pycache__/` or large temporary renders. `.gitignore` covers the first two.
