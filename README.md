# After Ash Studio — `hmphdev/after-ash-studio`

Public GitHub Actions **Blender asset studio** for After Ash. Blender runs **only on the
GitHub Actions runner** (`ubuntu-24.04`, `bpy==4.3.0`), never locally and never on the
author's phone. The local engine (`/root/After-Ash/native`) stays procedural C++.

## Why only important assets

The author's scope: *"use blender for the assets (not the redundant stuff but use it for
the imp stuff (e.g Characters)) dont run blender here. make github CI repo (public)"*.

So this repo builds **hero character work first** — the heroine (tailored near-black
charcoal coat, lapels, double belt with brass buckles and pouches, split coat tails,
thigh-high strapped boots, gloves, crimson scarf with two thin left-streaming pointed
tails, readable pale face with dark eyes/brows/lips, wind-swept tapered hair locks,
thin dark iron sword with brass crossguard). Terrain, rocks, grass, trees, snow and
ruins remain procedural C++ in `native/` — authoring those in Blender would be
redundant and would slow iteration on the infinite traversable world.

## Trigger CI

```bash
gh workflow run studio.yml -R hmphdev/after-ash-studio -f subject=heroine
# optional: -f quality=preview   (faster 16-sample renders; final = 28 samples)
gh run watch -R hmphdev/after-ash-studio
```

Pushing to `main` also runs the workflow with `subject=all`, `quality=final`.
Download the artifact:

```bash
gh run download -R hmphdev/after-ash-studio -n after-ash-studio -D /tmp/opencode/after-ash-studio-out
```

## Artifact contract (`out/`, artifact `after-ash-studio`, retained 14 days)

| File | Purpose |
|---|---|
| `heroine.glb` | glTF 2.0 binary, closed tapered lofted meshes, clean PBR materials |
| `heroine.blend` | editable Blender 4.3 source scene |
| `heroine_manifest.json` | bounds, part count, tri count, material list, conventions |
| `heroine_front.png` | 4-view Cycles CPU studio preview (front, `-Z` camera) |
| `heroine_three_quarter.png` | three-quarter preview |
| `heroine_side.png` | side preview |
| `heroine_back.png` | back preview |
| `manifest.json` | dispatcher summary |

Failure policy: `if-no-files-found: error`.

## Engine conventions (matches `native/src/scene/figure.cpp`)

- Right-handed, **metres**, `GL_CCW`, **+Y up**, figure **front = -Z**.
- Sole at `y = 0.0000`, height normalised to `1.732 m` (within `1.70–1.74 m`).
- Contrapposto rest pose: weight on the `+X` leg, `-X` leg stepped forward,
  upper-body `Ry(0.12) * Rz(0.045)` twist about the waist (`y = 0.98`).
- From a front camera at `-Z`, **world `+X` is screen LEFT** and **world `-X` is
  screen RIGHT**: the crimson scarf tails and wind-swept hair stream toward `+X`,
  and the thin iron sword in the `-X` hand angles ~36° down-right toward `-X`.
- glTF export uses `export_yup=False` so Blender coordinates pass through verbatim
  into the engine (Blender's default `export_yup=True` would rotate a `+Y`-up scene).
- Materials are clean constant PBR albedo/roughness/metallic only (no baked lights);
  cool slate-blue moonlight and warm fire rim are applied by the engine's renderer.
  Studio area lights exist in `.blend` for the preview PNGs only and are excluded
  from `heroine.glb`.

## Layout

- `.github/workflows/studio.yml` — CI workflow (dispatch + push on main)
- `art/heroine.py` — procedural bpy lofted-mesh heroine builder, renderer, exporter
- `art/studio.py` — dispatcher reading `SCULPT_TARGET` / `SUBJECT` and `QUALITY`
