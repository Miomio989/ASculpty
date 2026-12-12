# ASculpty agent manual (compressed)

CLI for deterministic 3D asset authoring. No GUI. JSON stdout, stable error codes on stderr. Units meters, +Y up, -Z forward. State is a small JSON recipe; meshes rebuild deterministically.

## Loop
1. `asculpty new project.json --mode realtime --preset warden` (or `--preset empty`).
2. Edit with `add`, `transform`, `material`, `rename`, `remove`, or atomic `run batch.json`.
3. `asculpty validate -p project.json --single-body` -> structural gate. Exit 2 = invalid.
4. `asculpty build -p project.json --preview --force` -> `build/asset.glb`, `report.json`, optional contact sheet.
5. LOOK at `build/preview.png` (six orthographic views). Judge silhouette, proportion, attachments, face/hands, garment read. Topology passing is NOT art approval.
6. `asculpty render -p project.json --pose pose.json --wireframe --force` for deformation/topology review.
7. `asculpty export -p project.json --out asset.glb --force` (portable PBR + skin) or `.obj` (static only).

## Profiles
- `realtime`: 6000 tris, 12000 export verts, 1024px textures, 64 bones, 4 influences. Mobile / mid-2000s envelope.
- `cgi`: 250000 tris, 500000 verts, 4096px, 256 bones. Safety caps, not art targets.
Override at creation: `--triangles N --texture-size N`. Budgets are enforced on the compiled scene; over-budget builds fail instead of silently exporting high-poly.

## Generators (`add KIND --name ID --options JSON`)
- `warden`: continuous SFW body + trousers/tunic/hood/boots/belt/satchel, 58-joint rig. Options: `resolution` 96..320 (default 192 realtime / 256 cgi), `palette` moss|ember|frost, `seed`, `proportions` stylized|natural|heroic. Hands are protected during decimation.
- `lathe`: `{"profile":[[height,radius]...],"segments":24}` ascending heights, positive radii; optional third column = Z radius.
- `sweep`: `{"points":[[x,y,z]...],"radii":r|[r...],"sides":16}` parallel-transport tube, capped.
- `box` / `ellipsoid`: blocking primitives, `size`, `radius`, `resolution`, `triangles`. Use for props/blockout, not final anatomy.

## Transforms & materials
`transform ID --translation x y z --rotation x y z --scale x y z` (Euler XYZ degrees; negative scale keeps outward winding).
`material NAME --color #rrggbb --metallic 0..1 --roughness 0..1 --texture path.png`. Textures must stay inside the project dir and fit the profile limit.

## Batch
`run file.json` applies `{"operations":[{"op":"add|remove|transform|material|budget|rename",...}]}` atomically; any invalid op rolls back the whole batch. Max 1000 ops.

## Painting (APainty)
`paint --script paint.apt --material Tunic --size 512 --apainty /path/to/bin/apainty.js [--force]`.
Runs APainty `new`/`run`/`export`, validates PNG, assigns `textures/Tunic.png`. Script must live inside the project. No vendored APainty; install it separately.

## Inspection
`list`, `inspect [--mesh]`, `schema`, `doctor`. `validate --out report.json` writes the full per-mesh report. Reports always list `review_required`: artistic_quality, reference_match, texture_seams, posed_deformation, target_engine_performance.

## Failure codes
`VALIDATION_FAILED`, `BUDGET_EXCEEDED`, `CLIPPED_SURFACE`, `SIMPLIFICATION_FAILED`, `OPEN_BOUNDARY`, `NONMANIFOLD_EDGE`, `INCONSISTENT_WINDING`, `INCOMPLETE_SKIN`, `UNNORMALIZED_WEIGHT`, `OUTPUT_EXISTS`, `APAINTY_NOT_FOUND`, `INVALID_JSON`, `UNKNOWN_OPERATION`. Fix the cause; do not bypass gates to force an export.
