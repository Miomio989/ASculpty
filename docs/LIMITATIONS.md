# Limitations (read before claiming production readiness)

This iteration delivers a working, tested procedural core and one stylized character recipe. It does not yet meet every aspiration in the README. Honest gaps:

- **Not a universal character system.** Wayfarer is one art-directed recipe. It is not a scan-based human, and "flawless anatomy for any subject" is not claimed.
- **Topology.** Implicit surfaces are watertight and simplified under budget, but they are not hand-authored quad retopology with animation edge loops. Garments are separate intersecting shells, not a single welded skin.
- **UVs.** Cylindrical authoring UVs are a starting point; there is no automatic overlap-free atlas, lightmap UV set, or baked normal/AO/displacement pipeline yet.
- **Rigging.** Weights are analytic proximity binds with finger joints. They pass normalization/hierarchy checks and pose without NaNs, but cloth/skin deformation quality still needs artist review and likely corrective shapes.
- **Rendering.** The CPU turntable is a diagnostic rasterizer, not a path tracer or engine integration. No PBR texture authoring beyond APainty base-color assignment.
- **Scene graph.** One character skeleton per project; static props can be added. No multi-rig scenes, animation clips, or blendshape export yet.
- **Formats.** GLB and OBJ/MTL. No native Blender/Maya project, FBX, or USDZ.
- **Performance.** Budgets are enforced geometrically; on-device Android profiling is not performed here.

Treat `review_required` in every report as a mandatory checklist, not a formality.
- **Faces are stylized blocking, not likenesses.** The generated head has brow ridge, lids, nose, lips, cheekbones, jaw and ears, but it is SDF-blended primitives: expect a mannequin/low-poly-game look, not a sculpted portrait. Expression, teeth/tongue, hair and facial blendshapes are absent; at realtime budgets the face detail is carried mostly by the (APainty) texture. Lips and nostrils are near the resolution limit of the realtime grid.
- **Realtime hands are mitten + thumb** unless `fingers=1` (CGi default); fingers merge below ~6 mm cells.
- **Slivers.** Realtime QEM decimation leaves ~8% thin triangles; `check` warns, it does not fix them.

## Known weak spots (0.9.0 examples)
- **Character example (0.12.0): `demon`.** A static, unrigged bull-headed demon; `gen human` is still the weakest generator (faceted head, stiff limbs) - the demon is built by hand from blob nodes, see `examples/README.md` for its weak spots.
- **Elf:** lace is geometry (scalloped tiers), not an openwork pattern; thin gold scrollwork cannot be drawn with `stroke` (toon ink swallows it), so trims are bands/stripes; the braid is a chunky `links` plait (readable at sheet scale, not a hair-strand sculpt); the skirt is a flared shell, not a fully simulated cloth drape; the toon head is a first pass (round, soft, wide-set eyes) and not yet a likeness-grade sculpt.
- **Alice:** the shoulder skin window is fixed in 0.9.0 (the puff-sleeve volume now fully covers the deltoid); hair locks are still blobby and hands are relaxed finger bundles.
- Shoes/boots are offset shells of the foot, so toe silhouettes are clog-like; a modelled last/sole is still missing.

## Known weak spots (0.10.0 examples)
- **`style=real` face.** At realtime budgets (head ~600 tris, 6.7 mm marching-cubes cell) the nose and jaw read as a faceted mask and the mouth is missing; a hand-modelled head, a finer head-only mesh pass or APainty-painted face texture is required before the Ranger can be called production-ready.
- **pbr mode** is a diagnostic look-dev shader: one key light, no GI/bounce, no transparency (glass is an opaque pale pane), no texture sampling.
- **Demon** has no wings; **Study** has no ceiling light and no props smaller than a mug.

## Known weak spots (0.12.0)
- `scales` needs vertex density: run it on a `refine=1` mesh and decimate AFTER; a 1-2 cell wide groove cannot be resolved. `groove=` colours triangles, not exact curves.
- `membrane` is a thin shell between rib curves, not a cloth simulation; billow is a fixed bulge, no wrinkles, no translucency.
- `refine=` snaps vertices onto the field but cannot recover features thinner than ~1 grid cell that marching cubes dropped (tips < 3 cells are removed as islands).
