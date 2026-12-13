# Examples

Three small, from-scratch models that show the **bare capabilities** of ASculpty at a clean, accurate standard. Each is built by one
session script and ships exactly **one JPG** with several views side by side.

| id | brief | mode | render |
|----|-------|------|--------|
| `ranger` | less stylized (realistic proportions) character | **real-time**, Oblivion class (<= 8000 tris, 27-bone rig) | `pbr` sheet + studio floor |
| `demon` | more stylized character (WoW register) | **CGi**, high-poly (hundreds of thousands of tris) | `toon` sheet + face close-up |
| `study` | small indoor scenery, the two camera-side walls removed (cutaway diorama) | real-time static scenery (< 8000 tris) | `pbr` hero views |

## Remake policy (read this first)
Examples are **remade from scratch on every major update iteration**: the previous iteration's scripts **and** JPEGs are deleted and replaced.
`manifest.json` records the iteration and the live set and must match the files on disk (a test enforces this). Never add an example without
a manifest entry and never leave an orphan script or image.

## Conventions
- Plain colours, linear/radial gradients and per-material `rough=`/`metal=` only - no image textures. Static poses. Units metres, +Y up, characters face -Z.
- Real-time examples obey their tier budget (`check` gates it); garments for real-time are single-layer shells (`thick=0 hide=1`, `check open=1`).

## Build / render (from the repo root)
```
asculpty session new mode=realtime tier=oblivion force=1 ; asculpty session run examples/ranger.asc
asculpty session new mode=cgi tris=500000 force=1        ; asculpty session run examples/demon.asc
asculpty session new mode=realtime tier=oblivion force=1 ; asculpty session run examples/study.asc
```
Each script ends with its `view sheet ... out=examples/<id>.jpg` line.

## Known weak spots (iteration 0.10.0)
- **ranger:** the generator's `style=real` head is the weakest part (nose/jaw read as a faceted mask at an 8k budget; see LIMITATIONS). Jacket is a smooth shell: no pockets/zip geometry.
- **demon:** the grin is a thin painted line, no wings yet, the tail is a plain tube with a cone tip, body proportions are toon-generic (build 0.9 is not yet "exaggerated muscle").
- **study:** walls are single boxes (no thickness detail at the window reveal), no ceiling light/ambient bounce; shadows come from one camera-attached key light.
