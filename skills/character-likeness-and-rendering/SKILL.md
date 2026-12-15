---
name: character-likeness-and-rendering
description: Match a 3D character to reference art through geometry, face identity, expressive mouths, texture projection, materials, staging and export verification. Use across human and creature character projects for recognizable appearance and speech animation, alongside character-articulation for body rigging and contacts.
---

# Character likeness and rendering

## Inputs and reusable scope

Read the character brief, visual references, approval criteria and project tool inventory. Keep character settings and current progress in project records. This skill supplies a reusable process; it contains no prescribed face proportions, character coordinates or scene-specific material constants.

Separate anatomy, identity, surface colour, lighting, animation and composition during diagnosis. A change in one can hide defects in another. Keep approved outputs and test alternatives in isolated scenes.

## Geometry and likeness

Inventory every visible body part, feature, prop and costume element. Compare silhouette, negative spaces, proportions and distinctive anatomy in neutral clay views. Missing or duplicated features need a structural correction when they affect geometry or motion.

Evaluate the geometry beneath clothing when anatomy is an approval requirement. Skin detail and tight clothing cannot establish muscle structure that the mesh lacks.

Landmark agreement measures selected points. It cannot prove matching jaw planes, cheeks, muscle relief or overall identity. Use front and profile references, cross-sections and consistent lighting. Check camera projection and side-view mirroring before interpreting fitting errors. Avoid fitting a neck to an outline that also includes the trapezius or garment.

Diagnose rounded or misplaced anatomy in the unposed bind surface first. Compare rest relief statistics across poses. If they are identical, the shape comes from the source mesh and a rig or weight change cannot sculpt it; a pose-dependent fold comes from the rig. Attribute the defect before choosing a fix.

When sculpting a neutral surface that carries generated fine relief, prefer a smooth ambient map of the space (a triangular or otherwise invertible map with a bounded Jacobian determinant that stays well above zero) over displacing vertices along smoothed normals. Normal displacement with transitions narrower than a few edge lengths folds relief, and flipped or sharply turned triangles show as black speckle in clay renders. A positive Jacobian map can preserve detail, but it does not guarantee the actual triangles: count self-crossings before and after, flipped and sharply turned triangles (and whether they are tiny slivers), and local stretch, then look at plain clay renders from front, quarter and side. Check that weights, bones, topology, UVs and vertices outside the edited region are unchanged.

Preserving source shape-key deltas through a neutral edit does not validate their motion. Any neutral change invalidates earlier posed and motion proofs; rerun them before claiming the pose still works.

A clean edge and a passing geometry check do not establish the intended mass. Judge silhouette depth and projection in side and quarter views against the reference separately, since a map that sharpens an edge can also move the mass forward. Record a rejected or partly successful proposal as such; do not describe it as approved or as art passing.

If the current base model cannot represent the required shape, evaluate another base or a detailed generated surface. Preserve useful rigging through transfer where possible. Record licenses and redistribution limits for each source asset and model.

## Facial shape and expression

Fit neutral identity before expressive motion. Preserve mouth interior, eyelids, eyeballs and separate teeth. Compare rest, blink, jaw-open and representative speech shapes.

Regularize dense landmark warps and merge nearly coincident controls. Exact interpolation can create spikes. Check the resulting surface between controls, including profile and hidden transitions.

Derive stylistic and facial choices from the reference. Avoid universal prescriptions for gender, age, muscularity or personality. Small expression adjustments must be reviewed on that face.

## Mouths, jaws and rigid teeth

Establish whether the character actually speaks with a mouth. Some designs use a mask, glow, body motion or another appendage. Match that behavior.

A mouth opening needs geometry that reveals an interior. Provide a lip or beak boundary, cavity, appropriate hinge and flexible corners where required. Select the boundary between the correct surfaces, especially between tooth rows. Compare open and closed states.

Treat teeth and rigid mandibles as whole rigid pieces. Per-vertex position thresholds can split one tooth between upper and lower jaw motion. Assign complete connected tooth components to their intended jaw. Soft lips and rigid teeth need different deformation rules.

Inspect mesh topology before choosing a cutting method. UV-seam vertex splits can make an imported mesh appear open to a Boolean solver. Use a welded analysis copy when necessary, preserving the production UVs. Check boundary continuity after cutting and avoid stretched triangles between moving mouth halves.

## Texture projection

Record the projection camera, reference crop and lighting. Align reference and render before projecting. Filter by source visibility and semantic surface type so eyes, hair, clothes and background are not painted onto skin.

Use the displayed shape mix and distinguish source topology from evaluated, subdivided or masked topology. Never reuse vertex indices across a topology-changing evaluation without correspondence.

Texture projection can carry baked shadows. Separate overall colour balance from local detail and test under the final scene lights. Ratio projection still requires compatible lighting; it does not automatically produce shadow-free albedo.

Protect eyelid rims, lip interiors and other narrow transition surfaces. Review profile and expression views for duplicated irises, lip seams and unpainted regions. Multi-view coverage should preserve sharp observed detail while filling genuinely unseen areas cautiously.

## Head, body and attachment continuity

Align donor heads with anatomical landmarks such as eye centers and neck cross-sections. Inspect front, side and back. Remove or trim overlapping source surfaces deliberately; coincident neck shells can z-fight or form bulges.

Keep transitions continuous across every facial shape key. Check identity and expression offsets after fitting. Fade projected garment/shadow information away from the neck and balance skin tones across the join.

Use object-ID and neutral-colour renders to identify which object causes a seam, collar gap or silhouette lump. Avoid compensating for an unknown geometry defect with lighting.

## Materials and lighting

Verify renderer and version capabilities before selecting shader settings. Compare material categories: skin, enamel, cloth, metal, crystal and organic shell. Tune under the intended lighting; numerical roughness and emission values do not transfer unchanged between scenes.

For shiny translucent forms, inspect silhouette, facet structure, transmission, internal interfaces, absorption and reflected light sources. Smooth amorphous geometry with a glass shader may read as jelly. Separate individual crystalline components before changing their facet geometry; a convex hull of an entire cluster can erase its structure.

When a highlight blows out, isolate lights one at a time. Check exposure, light direction, emission and reflection before repeatedly guessing shader values. Preserve colour and readable internal structure in both stills and motion.

Check linear versus display-space values in masks and compositing. Use formats that preserve signed values and required precision for flow maps and displacement data.

## Staging and animation

Match reference composition, support relationships, scale and depth. A floating subject, a subject hanging from above and one behind a console require different staging.

Avoid duplicating a prop in both the backdrop and the 3D scene. Check front, intermediate and background layers when a subject is meant to sit within fog or another volume. Account for camera motion when checking framing and backdrop coverage.

Judge hidden-hand and occlusion requirements from plain evaluated clay in the reference camera, without mask overlays that hide skin detail. Pair the render with a numeric whole-hand visibility fraction, since low palm visibility only says the back of the hand faces the camera.

Animate only intended speakers and parts. Compare quiet and loud speech frames; inspect rigid teeth, mouth interior, eyelids and neighboring surfaces. Review motion at normal playback scale as well as close-ups.

## Export and acceptance

Bake unsupported procedural material features deliberately. Verify which shape keys are identity, static fitting, corrective or animation keys before baking a pose. Zeroing all keys can silently remove fitted anatomy.

Reload the actual exported asset in an empty scene and render it. Check materials, skin coverage, garment edges, morph names, rigid attachments and animation. Source previews alone cannot reveal export losses.

Keep numerical results, visual observations and approval separate. A low landmark error, manifold mesh or successful export is one check. Acceptance requires likeness, anatomy, articulation, materials and staging to satisfy the brief.

Store compact comparison sheets, representative speech frames, tool versions, commands, source fingerprints and unresolved defects in the character's evidence record. Promote only transferable lessons, with limitations, into this skill.

## Technical references

- Blender glTF exporter: https://docs.blender.org/manual/en/latest/addons/import_export/scene_gltf2.html
- Blender shape keys: https://docs.blender.org/manual/en/latest/animation/shape_keys/index.html
- Blender Principled BSDF: https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html
- Blender colour management: https://docs.blender.org/manual/en/latest/render/color_management.html
