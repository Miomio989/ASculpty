# Architecture

ASculpty is a Python package plus a thin CLI. The web preview in the development sandbox is only a work summary; the product is the CLI.

## Layers
- `profiles.py` — explicit `Budget`/`Profile` contracts for realtime vs CGi.
- `mesh.py` — indexed triangles, corner UVs, material slots, 4-influence skins; weld/merge; seam-aware export vertex counting.
- `operations.py` — capped lathe and parallel-transport sweep; affine transforms with winding correction.
- `surface.py` — sampled signed-distance fields, smooth union, marching cubes, bounds/clip guard, voxel-scale sliver cleanup (recorded, not hidden).
- `simplify.py` — quadric decimation with barycentric UV/weight transfer, material transfer by face centroid, and protected-region simplification that welds shared borders (used for hands).
- `validation.py` — structural gates: finite positions, degenerate/duplicate faces, boundary/nonmanifold edges, winding, enclosed volume, components, UV tile, budgets, skeleton hierarchy, normalized weights. Returns `review_required` rather than claiming artistic quality.
- `character.py` — the Wayfarer recipe: continuous body, layered garments, analytic segment-proximity binding, 58 joints incl. fingers.
- `rig.py` — linear blend skinning for diagnostic poses.
- `export.py` — binary glTF 2.0 (embedded PNG textures, PBR, skins, inverse bind matrices) and OBJ/MTL. Atomic writes; OBJ refuses rigged meshes instead of dropping the skeleton.
- `renderer.py` — CPU z-buffer turntable for headless visual checks; no GPU/display dependency.
- `scene.py` — versioned JSON projects, strict validation, atomic batch operations, compile + scene-level budget audit.
- `painting.py` — subprocess adapter for the real APainty CLI; no shell interpolation.
- `cli.py` — JSON output, stable exit codes (0 ok, 2 validation, 1 input/error).

## Determinism
Projects store recipes, not baked binaries. Given the same recipe, seed, and library versions, geometry and exports are reproducible. Exports are byte-stable for identical input (tested).

## Quality stance
Structural validity is necessary but not sufficient. The renderer exists so an agent can look from multiple angles and after posing. The example is a stylized starter, not a universal production-character claim; see LIMITATIONS.md.

## Sculpting session (`asculpty session ...`, 0.4.0)
Two front-ends share one geometry core (`mesh`, `operations`, `surface`, `simplify`, `validation`, `export`):
- **Recipe CLI** (`cli.py`, `scene.py`): declarative JSON recipes that rebuild deterministically (`build`, `validate`, `export`).
- **Session CLI** (`session.py` + `cmds_*.py`): an interactive loop - numeric commands, `view`, `check`, undo - for iterative sculpting.
Session modules: `project.py` (JSON scene + content-addressed `.npz` mesh blobs; undo/redo are lists of scene states that share unchanged meshes by hash), `args.py` (tokenizer, typed keys, typo suggestions), `ctx.py` (object lookup, selections), `tools.py` (vectorised mesh tools: soft falloff, Taubin, Loop subdivision, extrude/inset, mirror, solidify, deformers, sculpt dabs, winding repair), `prims.py`, `blob.py` (SDF nodes -> one watertight surface, region tags), `humanoid.py` (anatomical table -> blob nodes + skeleton, real/anime/chibi), `skinning.py` (region-seeded diffusion skinning on the mesh graph, LBS posing, stress poses), `uvtools.py` (normal-clustered charts, min-area rotation, shelf packing), `raster.py` (bucketed vectorised triangle fill), `pbr.py` (GGX/shadow-map/SSAO shading, studio floor), `render.py` (numpy z-buffer visibility buffer; clay/normal/wire/weights/UV-checker views, sheets).
Each command runs as a transaction: on any error the scene is restored, so a failed command never leaves a partial edit. Convention everywhere: metres, +Y up, -Z forward (characters face -Z, left side is -X).
