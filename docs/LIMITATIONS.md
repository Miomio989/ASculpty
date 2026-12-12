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
