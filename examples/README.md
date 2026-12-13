# Examples

Four models: three props carried over from 0.11.0 (hard-surface bevels, one-surface organic forms from SDF blobs, exact painted borders) and, since 0.12.0, one **character**, the `demon`. Each is one session script and ships
exactly **one JPG** with several views side by side.

| id | brief | mode | render |
|----|-------|------|--------|
| `chest` | iron-bound wooden chest | **real-time**, Oblivion class (3.8k of 8k tris) | `pbr` sheet + studio floor |
| `teapot` | glazed porcelain teapot with gold trim | **CGi**, high-poly (~170k tris) | `pbr` sheet + studio floor |
| `mushrooms` | three fly agarics on moss, pebbles | **CGi**, high-poly (~205k tris) | `toon` sheet |
| `demon` | bull-headed winged demon, scaled hide, membrane wings (README principle 11) | **CGi**, high-poly (233k of 250k tris) | `pbr` sheet + studio floor |

## Remake policy (read this first)
Examples are **remade from scratch on every major update iteration**: the previous iteration's scripts **and** JPEGs are deleted and replaced.
Entries marked `carried_over` stay when they still build and pass on the new engine. `manifest.json` records the iteration and the live set and must match the files on disk (a test enforces this). Never add an example without
a manifest entry and never leave an orphan script or image.

## Conventions
- Plain colours, gradients and per-material `rough=`/`metal=` only - no image textures. Static poses. Units metres, +Y up, front = -Z.
- Real-time examples obey their tier budget (`check` gates it). Hidden faces are not modelled (the chest lid's open underside sits on the lip).
- Tests rebuild every script at a coarse blob resolution (see `tests/test_toon.py`); the committed JPGs use the resolutions written in the scripts.

## Build / render (from the repo root)
```
asculpty session new mode=realtime tier=oblivion force=1 ; asculpty session run examples/chest.asc
asculpty session new mode=cgi force=1                    ; asculpty session run examples/teapot.asc
asculpty session new mode=cgi force=1                    ; asculpty session run examples/mushrooms.asc
asculpty session new mode=cgi force=1                    ; asculpty session run examples/demon.asc     # ~1 min, ~1.5 GB peak
```
Each script ends with its `view sheet ... out=examples/<id>.jpg` line. The CGi blobs peak at ~1 GB RAM and take 20-30 s.

## Known weak spots (demon, 0.12.0)
- **Static and unrigged.** No skeleton/skin ships with the example (the blob is one `skin` region; limb regions + `rig map` would be the next step). Arms/legs are posed A-style; hands are four separate clawed fingers and a thumb, but finger joints are not modelled (one curled pose).
- **Hide is displacement, not sculpt:** QEM leaves flat areas coarse, so scale edges are slightly ragged at the silhouette; the groove colour follows triangles. Topology is decimated marching cubes, not animation edge loops.
- **Wings:** each side is 2 shells (bone skeleton + membrane sheet) that overlap at the bones and root inside the scapula mound, not welded; `check` reports the shell WARN. No wing veins or translucency.
- **Face:** the mouth is a carved slit (no tongue/teeth row, two tusks + two fangs only); eyes are blob spheres with cut pupils, no lids.
- **Belly plates / loin cloth** are simple ellipsoid stacks; the belt buckle and nose ring are plain gold.

## Known weak spots (props, carried over from 0.11.0)
- **chest:** lid boards are colour stripes, not geometry; no wood grain (no textures by policy); the lid underside/hinge are not modelled (closed chest).
- **teapot:** the spout bore edge is slightly rough (thin wall at marching-cubes resolution); no saucer/cup set; glaze has no environment reflections beyond the pbr sky.
- **mushrooms:** region borders that come from SDF tags (stem/cap, stone/moss) are triangle-jagged and show as a faint fringe under toon ink; the next step is exact iso-line borders for tags (like the gills already have). Gills are only visible from below.
