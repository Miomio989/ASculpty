# Examples

A small, curated set of characters that show the **bare capabilities** of ASculpty at a clean,
accurate standard — not depth studies. Each one is built by a single session script and shipped
with **exactly one JPG** that carries several views (front, 3/4, left, back) plus a face close-up,
so a reader can judge silhouette, proportion, face and garment read from one image.

## Remake policy (read this first)
Examples are **remade from scratch on every major update iteration**. When the tooling changes in a
new iteration, the previous iteration's scripts **and** JPEGs are **deleted** and replaced — they are
not kept around as stale artefacts. `manifest.json` records the current iteration and the live set;
it must always match the files on disk (a test enforces this). Do not add an example without a
manifest entry, and do not leave an orphan script or image.

## Conventions
- Plain colours and **linear / radial gradients only** — no image textures (`mat color= grad= gradmode=`).
- Static poses, no rig export needed; bodies stay one watertight shell, garments are closed shells
  offset clear of the body (no poke-through). Toon render (`view sheet mode=toon`).
- Units metres, +Y up, characters face -Z.

## Build / render
From the repo root, for each example in `manifest.json`:
```
asculpty session new mode=cgi tris=500000 force=1
asculpty session run examples/<id>.asc        # builds the character and writes examples/<id>.jpg
asculpty session check                        # structural gate (must pass)
```
The script ends with the `view sheet ... out=examples/<id>.jpg` render.

## Current set (iteration 0.9.0)
Built now: **alice**, **elf**. Planned, not built yet: **demon** (it is not in `manifest.json`; a test enforces that the manifest matches the files on disk).
- **alice** - cute anime Alice (Alice in Wonderland, non-Disney): blonde hair + black Alice band,
  blue dress, white pinafore apron, white stockings, black Mary Janes.
- **elf** - semi-realistic cartoon (Clash of Clans / Zynga register) blonde elf (`gen human style=toon ears=pointed`): thick bangs, two plaited
  braids (`braid`), silver circlet with a glossy blue cabochon, white dress with two scalloped lace tiers and a gold sash, long white gloves with gold
  cuffs, white knee-high boots with gold cuff / front stripe / toe cap.
- **demon** - (to do) World-of-Warcraft-stylized demon: bull head, large curved horns, vivid red scaled skin,
  leather wings, exaggerated musculature.
