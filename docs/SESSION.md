# ASculpty session - agent manual (compressed)
Interactive sculpting for AI agents: `asculpty session CMD ...` (or `asculpty-session`). State persists in a project dir between calls; you edit with numeric commands, then LOOK with `view` and run `check`. No GUI. (The declarative recipe CLI is `asculpty` without `session`; see AGENT.md.)

## Basics
- Units metres. +Y up, **-Z forward**: characters face -Z, their left side is -X (same as the recipe CLI). Triangle meshes.
- Project dir: `-p DIR` or env `ASCULPTY_SESSION` (default `./.asculpty-session`). Create: `asculpty session new [mode=realtime|cgi] [tier=ps2|psp|mobile|hl2|oblivion] [tris=N] [tex=N] [name=] [force=1]`.
- One command: `asculpty session box name=a size=1,2,1`. Batch (preferred, fast): `asculpty session run script.txt` | `run - <<'EOF' ... EOF` | `-c "cmd1 ; cmd2"`.
- Script: one command per line or `;`-separated; `"quotes"` for spaces; `//` comments. Keys ignore case/`-`/`_`. Typos are errors with suggestions. Flags before the command: `-k` keep going after an error, `--atomic` roll back the whole batch on error. A failed command leaves no partial change; exit code 1.
- Every mutating command = 1 undo step (persistent): `undo [n]`, `redo [n]`, `history`. Experiment freely.
- Realtime mode = hard triangle budget (tier or `tris=`): `check` fails the scene when exceeded. `mode cgi` = high budget, 4k textures.

## Workflow
1. `gen human name=hero style=real|anime|toon|chibi sex=n|f|m build=0.5 [height= fingers=0|1 pose=apose|tpose ears=round|pointed tris= cell= facedetail=0.3 polish=3]` -> ONE watertight skinned body + separate eyes + rig. Or build props by hand (below).
2. `view sheet` (front, 3q, left, back) after every few commands; `view front mode=wire` for topology; `view poses` for deformation; `view mode=weights bone=upper_arm.L`.
3. Shape: `select` + `move|rot|scale ... sel=@ falloff=R sym=x`, `sculpt`, `smooth`, `deform`. Re-mesh blobs for big changes (`blob`).
4. Dress: `select hero where="y>0.85 && y<1.3" ; clothe hero sel=@ name=shirt color=#c33 [thick=0 hide=1 offset= smooth=]` (shell inherits skin). Realtime garments: `thick=0 hide=1` (single layer, covered body faces removed).
5. `uv smart OBJ` (after geometry is final), `check`, `export out/hero.glb`.
Order matters: extrude/inset/subdiv/mirror/delete drop UV+skin (they would be stale): model -> UV -> rig/skin -> export.

## Selection
`select [obj] [name=sel type=f|v mode=new|add|sub|and] PREDICATES`: `all=1`, `box=x0,y0,z0,x1,y1,z1`, `sphere=cx,cy,cz,r`, `where="y>1 && abs(x)<.2"` (vars x y z nx ny nz area idx; faces use centres), `normal=nx,ny,nz tol=deg`, `slot=NAME,..`, `ids=3,5-9`, `shell=N`, `from=SET`, `grow=n shrink=n invert=1 none=1`, `sym=x` (also match the mirrored side). Commands take `sel=@` (set `sel`) or `sel=NAME`; no `sel=` = whole mesh. `sets [obj] [del=NAME]`.

## Commands
- Scene: `info [detail=1]`, `list`, `use`, `del A B`, `rename A B`, `dup [sel=] [at=]`, `merge A B name=OUT [keep=1]`, `split`, `mode`, `mat NAME [color= rough= metal=]`, `mat assign NAME [sel=@]`, `slotmat SLOT|* MATERIAL`.
- Primitives (all take `name= at= rot= scale= mat= color= replace=1`): `box size= seg=`, `sphere r= seg=` (cube-sphere), `cylinder r= h= seg= rings= rtop=`, `cone`, `capsule r= h=`, `torus R= r=`, `plane size= seg=`, `tube pts="x,y,z ..." r=a,b,c sides= rings=`, `lathe profile="y,r y,r ..." seg= subdiv=`.
- Edit: `move|rot|scale by= [pivot= sel=@ falloff=R fall=smooth|linear|sharp|const|sphere sym=x]`, `extrude sel=@ dist= scale= steps=`, `inset sel=@ t= depth=`, `subdiv levels=`, `smooth iters= [sel= falloff=]`, `mirror axis=x keep=pos|neg`, `weld eps=`, `delete sel=@`, `fixnormals`, `flip`, `solidify t=`, `offset d= [sel=]`, `deform bend|twist|taper|stretch axis=y amount= [lo= hi= dir= sel=]`, `sculpt brush=grab|inflate|smooth|pinch|flatten at= radius= strength= [dir= to= sym=x]`, `simplify tris=N` (closed meshes only).
- Blobs (smooth SDF union = one continuous surface, no glued parts): `blob new B` -> `blob add B sphere c= r= | ell c= r=rx,ry,rz [rot=rx,ry,rz] | capsule a= b= ra= rb= | box c= h= round= [rot=rx,ry,rz]` with `k=blend tag=REGION sym=x op=add|sub` -> `blob mesh B [cell=0.012 tris=N name=OBJ]`. Regions (tags) become material slots (`select slot=`), `skin auto` uses `rig map SLOT BONE`.
- Rig: `rig show|add NAME at= parent=|map SLOT BONE|clear`, `skin auto [obj] [iters= alpha=]` (region seeds, diffused along the mesh surface, 4 influences), `skin clear`, `pose BONE rot=rx,ry,rz [loc=]` (degrees about rest-pose world axes through the joint), `pose preset=arms_up|reach|elbows|squat|stride|twist|bow`, `pose reset`. Poses are for inspection (`view pose=1`, `view poses`); export stays rest pose.
- UV/texture: `uv smart [angle=66 margin=0.006]`, `uv layout out=`, `uv info`, `tex uvguide [out=]` (PNG for APainty), `tex assign MATERIAL FILE.png`, `tex apainty script="..."` (runs the APainty CLI).
- QA: `check [obj] [strict=1 open=1]`: topology (holes, non-manifold, degenerate), budget (triangles, export vertices incl. seams), shells (floating parts), x-symmetry, UV overlap/range, skin influences, slivers. PASS/WARN/FAIL per object + scene budget.
- Out: `view [front|back|left|right|top|bottom|3q|sheet|turn|poses] [mode=clay|mat|normal|wire|flat|weights|uv size= pose=1 persp=35 focus=head|face|hand|foot|torso|arm|leg|BONE|x,y,z fr=metres out=]`, `export FILE.glb|.obj [objs] [force=1]` (GLB keeps skeleton, materials, embedded textures).

## Inspecting details (do this before calling a character done)
`view front focus=face` / `view 3q focus=head` / `view front focus=hand` / `view 3q focus=foot` render a close-up of that region at full resolution (`focus=` also takes a rig bone name or `x,y,z`; `fr=` sets the half-size in metres; works with `sheet`). A whole-body view hides ears, lids, lips, fingers and toes.
`gen human` spends `facedetail` (default 0.30) of the triangle budget on head + hands (they carry the most readable detail per triangle) and the rest on the body; `facedetail=0` is plain uniform decimation. `polish=N` Taubin passes remove voxel stair-stepping before decimation (default 3). The default grid cell adapts so wide poses/fingers never exceed the sampling-grid limit; pass `cell=` to force one.

## Honest limits
Triangle meshes (no quad retopology). Blob bodies are uniform-resolution then QEM-decimated: fingers need `fingers=1` and cgi-size cells (>=6 mm). No face-shape sculpting beyond SDF nodes/brushes - refine with `sculpt` and compare views. `check` proves structure, not beauty: always look.

## Toon / anime rendering (0.5.0)
`view ... mode=toon` renders cel-shaded with thin weighted ink lines (MMD / Koikatsu look): banded light with cool-tinted shadow colours, one hard specular shape, a hair highlight band, rim light, and screen-space outlines in four weights (silhouette > depth overlap > material boundary > crease; each line is a dark version of the surface colour it outlines). Plain colours or two-colour vertical gradients, no image textures needed.
- Materials: `mat NAME color=#top grad=#bottom gradmode=linear|radial shine=0|1 gloss=0..1 rough=` (`grad` = bottom colour; `gradmode=linear` runs it over the material's own height range, `radial` from the region centre (top colour) to its rim (bottom colour) for painted volume; `shine=1` = hair band; `gloss` = hard highlight strength, default from roughness). Lines and gradients follow MATERIALS, not skin regions.
- View options: `ink=1` (line weight multiplier, 0 = off), `bg=#hex`, `ss=3` (supersampling), `label=0|1`, `scale=0|1`, `out=x.jpg` (JPEG, `quality=95`), `fmt=jpg`. `persp=28` gives a natural lens. `view sheet views=front,3q,left,back` picks the panels; `inset=face|head|hand|foot|x,y,z [fr=]` appends a close-up panel to the sheet (one multi-view JPEG with a face read).
- Painting by predicate: `select OBJ where="..." name=sel smooth=N` then `mat assign MAT OBJ sel=@ smooth=N` (`smooth` = majority-vote clean-up of region borders). Use planar `where=` cuts (not skin regions) for garment edges: skin-region borders are noisy.
- `clothe ... border=10` Taubin-smooths the cut edge of a garment; pinch points of the selection are repaired automatically (no non-manifold shells).
- `torus major= minor=` (keys ignore case, so `R=`/`r=` collide).
- Examples: `examples/` is a curated set remade each major iteration (see `examples/README.md` + `manifest.json`); each character is one `.asc` script ending in a single multi-view `view sheet ... inset=face` JPEG.

## Garments, strokes, anime shading (0.6.0)
- `gen human style=anime sex=f height=1.60 armangle=58 ...`: anime body/face (smooth tapered limbs, V-line jaw, tiny nose/mouth, big eyes seated flush). `armangle=` = arm angle below horizontal in degrees (24 = A-pose-ish, 58 = relaxed).
- `cut [obj] where="expr" [keep=both|pos|neg mat=POS negmat=NEG]`: NUMERIC expression (vars x y z nx ny nz), triangles are split exactly along expr=0. Cut BEFORE `select where=` / `clothe`, and garment borders become straight, clean lines. Stripes: `0.002-abs((y+x*1.1)%0.034-0.017)`. Combine fields with `min`/`max` (min = AND, max = OR). Near-curve vertices are snapped off the curve by ~2% of an edge so no sliver triangles are made.
- `skirt name= y0= y1= top=rx,rz hem=rx,rz [at=cx,cz curve= folds= amp= foldpow= scallops= scamp= fit=OBJ fitslots=a,b pad= seg= rings= thick= mat=]`: cloth ring from waist y0 to hem y1, pushed outside the body hull of `fit`. Ruffles: a second short skirt whose top radii equal the parent's radius at that height and the SAME `folds`/`amp` with `foldpow=0` (otherwise it zig-zags through the parent); use `seg >= 10 * folds`.
- `stroke name= on=OBJ[,OBJ] pts="x,y x,y ..." r=a,b,c [lift= sym=x mat= side=front|back]`: tube laid on the surface seen from the front (heights come from the surface): brows, lashes (`on=body,body_eyes`), mouth, lacing.
- `mat NAME soft=0..1`: toon normals diffused over the mesh (skin: 1, hair 0.75, boots 0.6): clean painted shadow shapes; creases are not inked on soft>0.5 materials.
- Eyes (`gen human`): slots eye_white, iris, pupil, iris_rim, eye_hi; CGi anime/chibi use 36x48 spheres, realtime keeps 12x12. `view hero` = low-elevation 3/4 camera. Render memory: `size=1200 ss=3` fits a 4 GB machine; 1400 does not.

## Example-remake tooling (0.7.0)
- `lock BLOB pts="x,y,z x,y,z ..." r=r0,r1,.. [k=0.01 seg=10 sym=x tag=hair op=add]`: a tapered curved tube swept on a spline, added to a blob as capsules (only the root blends into the existing blob, so locks stay rippleless). Hair locks, bangs, braids, tails.
  Hair recipe: scalp `ell`, then `blob add hair ell ... op=sub` for the face volume AND a `box op=sub` over the eye/cheek zone (a solid cap leaves a hair film inside the sockets), then locks, then `blob mesh`.
- `face BODY [lashw= browh= smile= blush=0|1 replace=1]`: anime face paint (upper lid + flick, lower lid, brows, nose tick, mouth, blush hatching) placed from the generator's landmarks (stored with the body by `gen human`). Never hand-guess eye coordinates.
- `skirt ... arc=a0,a1 fit=OBJ[,OBJ]`: `arc` (degrees about Y, x=cos z=sin, front=270) builds an open wrap (apron); `fit` takes several objects, so an apron fitted to `body,skirt` stays outside the dress folds.
- `view sheet ... inset=face|x,y,z fr=0.17 iview=front|3q|... ilabel=TEXT`: the close-up panel is frontal for faces (a 3/4 face crop distorts features).
- Anime eye: iris 66 deg, pupil 21 deg (thin sclera sliver), eye 72x96 tessellation in cgi; the lid line is painted by `face`, not modelled.

## 0.9.0 additions
- `gen human style=toon` (default 1.62 m): semi-realistic cartoon (Clash of Clans / Zynga register). Realistic face construction (nose, lips, brow ridge, ears) on a big head with full cheeks, big low-set eyes (iris 56 deg), chunky readable limbs. Use `ears=pointed` for elves (tips swept up and back, shorter and wider than `real`). Paint with `face BODY lashw=1.35 browh=1.05 smile=1.5`; tint lips with `stroke on=BODY pts=... mat=lip lift=0.0003` placed from `chin` (lips sit near chin+0.0205/0.0345 x head/0.23), never with a box selection (jagged edge).
- `braid BLOB pts="x,y,z ..." r=halfwidth0,halfwidth1,.. [pitch=0.045 mode=links|plait|rope strands=3 flat=0.8 slant=48 side=1,0,0 k=0.0035 tag=hair sym=x]`: plaited braid swept along a spline, added to a blob so it fuses with the scalp (one watertight surface). `links` (default) = chunky leaf links alternating side and depth (reads clearly in toon shading); `plait` = thin strands interlaced over/under; `rope` = helix. `r` is the HALF width and tapers; `pitch` one weave period (use ~1.6-1.8 x half width); `side` = direction the braid is widest in. Finish the end with a small gold hair tie (`sphere ... scale=1.25,0.55,1.25`).
- Thin `stroke` lines (< ~3 mm) look like dark scribbles under toon ink: use geometry (extra skirt tiers, `mat assign` bands on a clothe shell, SDF `lock` loops for bezels) for trims. Tiny torus bezels trip the zero-area triangle gate; sweep a closed `lock` loop in a blob instead.
- Cuts perpendicular to a limb: `cut body where="(abs(x)-sx)*dx-(y-sy)*dy-L"` (unit axis dx,dy from the shoulder joint, L metres along the arm) then `select ... where="<same expr>>L && abs(x)>..."` for gloves/sleeves with a clean square edge.
- `blob mesh` / marching-cubes output drops sealed cavities (inside-out shells created when a subtract ends up enclosed by locks); `check` therefore no longer fails on invisible voids.

## 0.10.0 additions
- `view ... mode=pbr`: physically-inspired software shading - GGX specular + Lambert from the material's `rough=`/`metal=`, one shadow-mapped key light (normal-offset, PCF) attached to the camera, cool fill, hemisphere + environment-reflection ambient scaled by screen-space AO, ACES filmic tonemap. `floor=1` adds a studio ground plane at the model's lowest point that catches the contact shadow (needs an elevated camera). Labels/scale bars are off by default in pbr.
- Camera syntax: any `view`/`views=`/`iview=` accepts `azDEG` or `azDEGelDEG` (e.g. `az212el28`, `az-40el-10`) besides the named views. Remember the camera at az215 sits at -X,-Z: walls on that side hide a room, so cutaway scenery omits them.
- Rasteriser (`raster.py`): triangles are bucketed by bounding-box size and filled in vectorised batches (14x faster than the per-triangle loop on a 170k-tri model; identical depth, edge ties may differ by a pixel); only >32 px triangles use the loop. The shadow map reuses it.
- Real-time recipes: `gen human style=real tris=5600 facedetail=0.6 cell=0.0067` + `clothe ... thick=0 hide=1` + `check open=1`.

## 0.11.0 additions
- **Crease-aware shading.** Normals are no longer one averaged vector per welded vertex: faces that meet at an angle above the crease (default 45 deg) keep a hard edge, smoother joins stay smooth (angle-weighted, like Maya soft/hard edges). `view ... crease=DEG` (0 = flat, 180 = all smooth). The glTF/OBJ exporters split vertices at the same creases, so what you see is what you export, and `check` counts those split vertices in the export-vertex budget. Boxes, caps and panels no longer render as smeared pillows.
- `box ... round=R [rseg=N]`: true rounded edges and corners (radius exactly R, clamped below half the thinnest side; `rseg` = segments per 45 deg of the arc, default 2; `seg=` still subdivides the flat runs). Hard-surface props need bevels: an edge with R >= 8 mm catches light; use `rseg=1` for real-time. Watertight and outward-facing.
- `blob mesh` is memory-bounded (x-slab evaluation, running arg-min for tags): a 1.7 mm cell on a 0.4 m scene peaks under 1 GB instead of being OOM-killed. `blob mesh ... tris=N` can still refuse (`Edge collapse changed surface validity`) on very thin features: raise the cell or the budget.
- Blob tags come from the nearest ADD node only (a subtracting node cannot tag its carved surface) and tag borders are per-vertex, hence jagged. Paint carved or sharply bounded regions with `cut where="T-abs(<ellipsoid or plane expr>)" mat=...`: the border is an exact iso-line (see the gills in `examples/mushrooms.asc`, the gold lines in `teapot.asc`). Limit a band to one part of the model with `min(band, 0.112*sqrt(1-((y-cy)/b)^2)+margin-sqrt(x*x+z*z))`.
- Recipes: build capsule chains FIRST with `k=0` (hard joins, no scalloped bumps) and blend the main body into them with `k>0`; dense spline samples (30+ capsules) read as one smooth tube.
- Examples remade: `chest` (real-time), `teapot` (CGi, pbr), `mushrooms` (CGi, toon). The old characters were removed.

