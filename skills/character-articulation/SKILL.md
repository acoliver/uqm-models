---
name: character-articulation
description: Build and validate articulated humanoid or creature models from visual references. Use for skeleton fitting, skin-weight transfer, joint limits, IK, leaning or reclining, crossed limbs, hand grafts, finger motion, appendage separation, body contacts, clothing deformation and preservation of detailed anatomy. Applicable across characters and projects.
---

# Character anatomy and articulation

## Scope and record keeping

Apply this workflow to a new character using its references, topology, rig and intended motion. Discover project paths, software versions, coordinate conventions and hardware before running tools. Read local project instructions and current approval criteria.

Keep reusable methods in this skill. Store character names, measurements, bone maps, parameter values, trial logs and approval state in the character's work directory. Add a lesson here only with its preconditions, limitations and a validation method. An experimental improvement on one model is insufficient evidence for a universal recipe.

## 1. Specify the visible result

Record:
- Reference images and their camera/projection assumptions.
- Visible anatomy, silhouette, proportions, body-part counts and desired material appearance.
- Intended joints, degrees of freedom and motion range.
- Required contacts: supporting elbow, gripping fingers, hand on a surface, feet on the floor.
- Occluded landmarks and what remains uncertain.
- Approval gates and features that must survive unchanged.

Use the brief's anatomy and build. Avoid universal muscularity limits, sex-based face presets or fixed body proportions. Examine geometry in neutral clay lighting before clothing and texture can conceal its shape. Preserve approved work and isolate alternatives.

## 2. Separate shape, binding and pose

Inspect three independent states: unbound neutral surface, bound neutral surface and posed surface. This identifies whether a defect comes from anatomy, skeleton placement, weights or the pose.

Build articulated bodies in a neutral pose with separation around limbs. An image-to-3D mesh of a folded pose may already fuse touching surfaces. A skeleton alone cannot repair missing upper arms, closed mouths or fused garments.

Keep fine surface geometry when it carries required anatomy. A coarse cage can drive a detailed surface, but replacing the surface with that cage can erase relief despite a small average fitting error. Measure silhouette, cross-sections and local relief separately.

## 3. Interpret references with uncertainty

Export measured image-plane landmarks separately from estimated 3D coordinates. Store image dimensions, crop transform, left/right convention, normalized coordinates and detector confidence. Overlay the landmarks and inspect them.

A hidden wrist may be inferred from the middle of a forearm. Treat low-confidence landmarks as intervals or soft constraints. Single-image depth is ambiguous; use side references, contact geometry or a pose library to constrain it. Reprojection error alone cannot establish anatomical correctness.

Calibrate camera orientation and scale before mapping pixels to the rig. Retaining a previous candidate's coordinates is a stability constraint; identify it separately from reference matching.

## 4. Fit the skeleton and calibrate axes

Measure joint centers against the actual rest surface in front, side and quarter views. Cross-section centers can help locate shafts; they do not uniquely identify a shoulder socket. Record uncertainty and distinguish a bone-direction mismatch from a segment-length mismatch.

Check continuity at each joint. An IK bone tail, a hand bone head and the wrist surface center may differ. Target the intended anatomical endpoint explicitly. If using an offset correction, verify the actual endpoint after solving.

Calibrate local hinge and twist axes with small test rotations. Joint limits must account for the rest bend and local axes. Recalibrate after changing the bind skeleton. Compute anatomical angles from evaluated segments as a separate check. Never copy an Euler limit from an unrelated rig.

For forearm rotation, compare the control axis with the fitted elbow/wrist centers and skin shaft. Measure the actual wrist trajectory during isolated rotation: an off-axis endpoint can orbit substantially even with unchanged bone lengths. Test axis correction separately from skinning changes. Rebuild matching forward and inverse swing/twist coordinates, test round trips and physical axis directions, and reassess limits; copying old parameter values into a new frame is not a valid conversion.

Audit the set of coordinates the solver can change. List every degree of freedom, including shoulder-girdle motion and any constant written by the pose-apply function. A hardcoded girdle value silently removes reach: protraction moves the shoulder sockets forward without bone translation and changes how far forward an elbow can sit at a given height. Add such a coordinate only after a neutral series shows identity at zero, unchanged bone lengths, unmoved non-descendant bones, parameter read-back from evaluated pose matrices within floating-point tolerance, and a strain and crossing sweep over its range. Treat a range that strains skin as outside the clean range even when the exact collision gate passes.

Measure a twist-axis defect on both sides of a symmetric body; a defect found on one forearm may exist on the other. Isolated twist with a stationary-wrist test measures it directly. Fixing the axis removes the orbit; whether it also removes crossings needs same-budget solves with and without the fix. Decide whether to clone a twist helper to the opposite side with a pre-registered rule (total crossings, worst-pose regression, strain) and keep the opposite side off when the rule fails. After a coordinate-frame change, convert stored poses and check them against the limits: converted legacy poses can fall outside a recalibrated range.

When changing bind frames, preserve original sources and correctly transform poses, weights and attachments. Verify rest coordinates, UVs, topology and intended segment lengths. Rest preservation proves only that invariant; inspect deformation independently.

## 5. Transfer skin weights without losing anatomy

Restrict transfer by anatomical region and surface visibility before finding nearby cage vertices or triangles. A missing body surface beneath clothing can make a nearest-surface query select a hand for a waist vertex.

On irregular dense triangulation, nearly coincident vertices with discontinuous weights can tear dramatically. Inspect weight differences across short edges and posed edge-stretch ratios. Spatially smooth weight fields can help, but require region barriers to avoid sharing influence across nearby separate parts.

Before correcting a posed pinch, inspect every bone influence on the affected vertices, including small weights from distant anatomical regions. A small unrelated influence can pull skin far from its limb during posing. Localize suspects in true rest using joint-chain position, surface anatomy and provenance; a dominant-bone region label alone does not establish an erroneous influence. Test influence families separately on identical poses, record exact changed vertices and renormalization, and preserve valid joint blends and torso anchors. Compare causal ablations across rest and multiple poses, with shaded before/after views as well as numerical diagnostics.

A binding change makes dependent contact corrections unvalidated. Test the existing corrections on a separate copy through their intended motion range, including activation, contacts and unchanged regions. Rebuild corrections that fail; retain those that pass the renewed checks. Preserve the source and neutral geometry; freezing defective weights is not a validation goal.

Normalize weights and test boundaries. Use twist bones and suitable weight gradients for flexible tissue. Compare linear and dual-quaternion skinning where supported; inspect both collapse and bulging. Test corrective smoothing on a restricted region and reject it if it removes muscle relief or worsens folds.

When adding twist helpers, preserve the combined original influence and record the redistribution. Derive helper motion from the current pose; document whether this requires a script, constraint, driver or baked animation. Test a full-follow compatibility mode before distributing twist. Preserve anatomical collision labels when a helper becomes the dominant influence, and verify that no vertices or triangles disappear from validation. Inspect plain shaded skin as well as weight overlays, which can conceal creases and muscle relief.

For strain at a large girdle rotation, correlate edge strain with the gradient of the girdle weight share (a first-order model: strain follows the share difference times the rotation lever over edge length) and run same-pose ablations of candidate influences before editing weights. Test a candidate weight change at the neutral baseline pose as well as the target pose, and reject it when it creates crossings or moves baseline geometry. On one model a gradient limiter lowered tension edges and added self-crossings; the untested alternative was a scapular glide helper driven by a fraction of clavicle protraction.

Pose-driven corrective shapes can restore joint volume. Measure their benefits and costs: surface area, cross-sectional dimensions, stretch, collapse and intersections. Keep corrections zero at rest. Do not interpret a larger palmar area as proof of whole-joint volume preservation.

For a local contact displacement field, assemble sparse operators and reuse factorizations. Refresh constraints on newly intersecting faces each iteration. Preserve duplicate-vertex continuity using rest-space equivalence and keep intended grip patches fixed. Solve a smooth displacement field rather than smoothing away the surface itself. Check area, normal orientation, compression and fine relief before accepting fewer intersections.

Map posed corrections back through the actual deformation operator. With dual-quaternion skinning, a linear-blend inverse can be wrong; a conditioned finite-difference per-vertex Jacobian is an option. Validate step-size convergence and the evaluated result against the posed target after saving and reopening. A correction tested at one pose remains a named prototype, saved inactive, until its activation and motion range are validated. For rest tests, reset translation and scale as well as rotation; interpolating rotation alone may retain pose offsets.

## 6. Separate rigid and flexible appendages

Label parts with geometry, semantic masks and multi-view visibility. A front-view rectangle or radial falloff can select a garment behind the intended appendage. Inspect depth and boundary selections before assigning weights.

Flexible limbs need graded weights and a suitable bone chain. Preserve continuity at their roots. Rigid beaks, claws and props can use rigid islands, explicit hinges and capped or overlapping joint geometry. Garments and feathers follow their own intended attachments. Rigid weighting of every appendage prevents believable flexible motion.

Move one part at a time and verify that unrelated vertices stay still. Test the root, tip and intermediate bends.

## 7. Fit hands and test digits

Apply the complete donor-to-recipient transformation to both hand geometry and the rest skeleton. Include anisotropic scale and lateral adjustments. A successful initial rigid transform does not validate later geometry changes.

Check wrist center, palm orientation, every finger joint and five distinct digits. Restrict seam edits to an explicit transition band. Record changed-vertex counts, maximum displacement, boundary/non-manifold edges and triangle slivers. Test seams under wrist motion.

Specify MCP, PIP and DIP angles for each curl test, including thumb conventions. Test small, moderate and intended maximum bends with arms neutral, then with the target arm pose. An authored half-curl passing collision checks provides no evidence about full flexion. Test finger-to-finger and finger-to-palm collisions separately from body-region checks.

## 8. Solve pose and contact together

Start from a plausible reference pose. Use IK with pole targets for limb placement, explicit elbow/knee objectives and wrist/palm orientation. Joint direction vectors alone leave twist ambiguous.

Maintain independent objectives for:
- Visible reference landmarks and silhouette.
- Anatomical joint limits and preserved segment lengths.
- Surface contacts and support.
- Interpenetration depth and extent.
- Stability relative to the starting pose, when appropriate.

Use contact surface locations, normals and clearance. Bone endpoints and heuristic tip samples are proxies; validate the actual hand and limb surfaces. Differentiate intended touch from deep penetration. Unsigned distance cannot enforce nonpenetration. Use oriented triangle-surface clearance with explicit boundary-reliability checks, and keep penetration feasibility separate from contact cost so improved proximity cannot pay for buried geometry. Test the constraint on separated and penetrating analytic cases before fitting a character.

Validate the composed joint rotation against the intended anatomical coordinates. Multiplying flexion and deviation rotations can introduce unintended axial twist. A calibrated swing-twist parameterization can avoid this; test angle recovery across the allowed range and recheck the evaluated pose.

Solve in stages: torso/support, limb placement, hand orientation, individual digits, then combined motion. When one contact remains, consider bounded local changes before restarting a full-body search. Prevent a lower collision count from winning through a dangling hand, floating limbs or a displaced silhouette.

Guard contact metrics against silent redefinition. Freeze the integer triangle ids of each contact patch, assert them unchanged after later library imports, and compute patch distance from the closest triangle surface. A mean of a different vertex window compared against a surface patch can disagree by tens of millimetres. Before calling a pose a regression, reproduce the stored baseline numbers with the original procedure. Register targets by overlaying the reference crop on the render with documented marks and confidence; a target believed reference-consistent can sit far off, and hidden palms and wrists are not landmarks. When reference limb lengths differ from the mesh, use heights and limb-relative positions as constraints.

Keep feasibility and contact in separate rows. Folding a clearance penalty into a weighted least-squares objective lets contact buy penetration; a toy test with a contact target inside the body shows burial growing as the contact weight grows. Use a violation-only phase first. Enter the contact phase only from zero violation and zero exact crossings, accept steps only when every re-evaluated row stays feasible and contact improves, and test the contract on analytic separated and penetrating cases before the character.

Do not equate a hidden palm or a high pose with a hidden hand. Measure whole-hand, palm and finger occlusion with ray casts from the reference camera, in several views. A pose-path diagnostic that reaches a hidden hand only through large crossing counts documents the path and stays out of the candidate list.

Crossed-limb contacts form a coupled problem. Moving one upper arm changes the target surface for the opposite hand. Preserve the intended surface-relative contact and allow the opposite limb to respond, rather than permanently locking both hands in world space. Recheck every affected region pair after a local correction. Failure within one bounded search does not prove that no anatomical pose exists.

Measure grip on the actual pad surfaces, with facing normals, minimum gap and a defined contact-patch statistic. A fingertip touching while the palm and proximal phalanges hover is a different result from a wrapping grip. State which the reference requires. Keep skin-gap metrics separate from bone-tip proxies and record whether joint angles use zero or a straight angle for extension.

Choose contact patches separately for each hand's reference role and inspect their posed locations. A hidden hand may contact an underside surface while a visible hand wraps the front. Use positive closest-surface distance for attraction; an unreliable sign beyond an open patch boundary must not become a contact reward or a penetration claim. Count threshold coverage directly from distance arrays. Low visibility of palmar faces can simply mean the back of the hand is exposed; assess the complete hand and fingers when the reference requires occlusion.

Use smooth objectives for optimization where feasible, with parameter steps large enough to survive the evaluator's floating-point precision. If finite differences return zero, test the perturbation and evaluation path before trusting convergence. A solver success flag with a zero step is insufficient: inspect gradient and constraint scaling, and test for a feasible descent direction independently when practical. Preserve exact collision checks as independent validation. Stop repeating unchanged parameter searches at a local minimum; inspect which constraints or geometry prevent progress.

Before any corner, sweep or optimization over a runtime control, run a zero-response test: perturb each free parameter alone and confirm that the intended joints AND the intended mesh regions move, that unrelated vertices stay still, and that zero reproduces the captured source exactly. Legacy boot code can replace a setter with a frozen stub, so a parameter that is bounded, saved and logged may still do nothing. Corner poses that read identical meshes are one pose, and any clear-corner claim built on them is invalid. After fixing a control, repeat the corner test on the actual geometry.

When a parameter schema keeps its indices but changes meaning (absolute angle to delta from a captured base, for example), give the new meaning a version and store the base in the file's property metadata. Otherwise a reopened file can apply the base twice or reinterpret older saved values. Test save, reopen and reapply with a nonzero value, and test that zero returns the source.

Run every staged route with the controls it needs actually free, and record the free set per stage. A stage that never frees the digits says nothing about digits. A waypoint that releases one limb (for example to make room) is a waypoint, not a result: report its contact numbers as waypoint values, and judge the final stage by the final goal. Zero crossings at a stage do not mean the goal pose was reached; compare contact patch distances and visibility. If restoring the released limb brings back crossings and burial, the route failed even though every intermediate was clean.

Measure occlusion per region (back of hand, palm, fingers, whole). The fraction of vertices visible from the camera differs from the projected visible area, and a surrogate row (silhouette hull, rear-surface depth) guarantees less than a rendered result. Check the rendered view after any surrogate-driven change. A low visibility reached through crossings or buried vertices is not hiding.

Forearm or limb slopes quoted from an image are estimates. Measure bone slope and skin principal-axis slope from the evaluated rig separately and label which one a target uses.

## 9. Validate collision coverage

Build trees from evaluated geometry in a common coordinate system. Restore temporarily disabled modifiers afterward and document whether the check represents the final surface or a lower-resolution proxy.

For saved-file validation, capture the reopened pose channels and evaluated surface before importing helpers that may reset the scene. Verify restored or reconstructed evaluation against that capture. Reapplying solver parameters without this comparison only tests a reconstructed pose, not the saved artifact.

A calibrated range recorded as 'clean' needs a definition. If it means no sampled intersections, call it intersection-clean; it does not show that skin strain, stretch or weight-gradient artifacts are absent, so do not call it strain-free or skin-valid without a strain measurement.

Report separately:
- Triangle intersection pairs, with duplicate-pair counting convention.
- Penetration depth, with the inside/outside method and sampling coverage.
- Contact distance and intended support.
- Joint angles, endpoint error and motion continuity.

Sparse samples can miss small interpenetrations. Check all relevant hand/forearm triangles or vertices for final contact validation. Signed distance inferred from normals on an open region can be misleading. Depth measured only at intersection-boundary vertices is not a maximum for the whole penetrating volume.

A small intersection ring can surround a deeply buried digit or appendage. Map intersecting faces to anatomical parts, donor/source IDs and deform weights; inspect an isolated colour-coded view and a diagnostic cutaway. Check containment throughout the part, including regions beyond the entry ring. Diagnostic cutaways must not modify the production asset.

If a digit's root is already inside another surface, flexing distal joints cannot clear that root. Test palm orientation and anatomical forearm twist while retaining contact and joint-location constraints. Validate actual anatomical joint centers separately from bone-axis angles when bone endpoints do not coincide with those centers.

Sampled clearance rows can report feasible while exact triangle intersections remain. Feed intersections the exact gate finds back into the constraint set as witnesses (triangle pair, barycentric tracking, oriented clearance) and iterate until the gate reports zero. Check label bookkeeping on the real mesh: polygon versus triangle indices can mismatch silently, so test that triangle counts equal the sum over polygons of (vertices minus 2), that labels are per polygon, and that helper-dominant faces and every region pair keep their labels. One failing early phase can hold the solve outside its constraints until all articulated rows are feasible; record the crossing trace as evidence.

Validate every closed proxy against the actual skin. A convex hull or slab union is conservative and treats concave hollows (sternum, armpit, waist) as forbidden air. Report its error distribution on the real surface, and use it for guidance only; the exact gate stays the authority. State each numeric threshold with its units, the metric that uses it and its origin, since a solver margin and a mesh-metric margin are different numbers.

Zero exact crossings do not prove zero burial: a small intersection ring can surround a deeply buried part. Add a ray-parity burial test with adjacent anatomical roots excluded, and report the clean-baseline result under the same exclusion so adjacent-root false positives are visible.

Exclude shared-vertex triangle contacts where appropriate. Broad anatomical-neighbor exemptions can conceal an upper arm sinking into the torso; add checks away from the true joint connection. Never increase collision allowances simply to pass a failing pose.

## 10. Review and export

Render neutral and incremental joint-motion sheets in front, quarter, side and back views. Use consistent cameras and lighting for comparisons. Inspect shoulders, underarms, elbows, wrists, palms, digits and seams at readable scale. Check the whole pose against the reference as well as close-ups.

Once body anatomy and articulation meet the approval gate, fit clothing. Simulate garments from a valid initial state through a gradual pose transition. Validate collision-modifier order, pinning and rigid attachments. Hidden covered skin must remain available to anatomical checks.

Reload the exported asset into a clean scene. Verify actual geometry, materials, morph names, bind transforms and animation. Export validation is distinct from the source-scene preview.

## Evidence contract

Each experiment records source fingerprints, changed components, reproducible commands, reference assumptions, exact motion ranges, metric definitions, comparison renders, remaining defects and approval state. Separate numerical improvement, visual improvement and acceptance. Preserve a failed trial as project evidence when useful; do not promote its settings into this skill.

## Coverage gradients and occluder identity

When a contact coverage percentage is flat outside its threshold, optimize the equivalent order-statistic distance: at least k samples within distance d is equivalent to the kth sorted sample distance being at most d. Keep the raw count as an independent final gate. Test equivalence at ties, odd/even sample counts, exact thresholds and non-finite inputs; also verify a nonzero directional derivative on a far-contact example. Define solver tolerance separately from the raw gate.

For a hidden-hand requirement, record which anatomical surface occludes the hand and test the intended forearm ordering. A small visible fraction can result from the wrong limb or from penetration. Report projected visible area separately from uniform vertex visibility. A front-of-torso clearance measurement does not establish ordering between the two forearms. Waypoints must meet their own contact/frame goals before a subsequent grip-restoration stage begins.

## Stage feasibility and stop diagnostics

In a Phase I/II solver, trace each mandatory contact, orientation and height bound into the actual feasibility vector. A metric present only in the Phase II objective does not constrain Phase I. Test the assembled problem on real poses that violate each goal, including both ends of a height band. Check anatomical pair identities directly. Freeze target-side coordinates when a contact stage assumes a stationary target; verify both coordinates and evaluated bones remain fixed.

Serialize each anatomical target's reference pose, version, frozen/free coordinates and patch ids or selection rule with the saved state. A fresh validator must load that reference and verify both frozen coordinates and rederived patch identity. Keep descriptive provenance consistent with the computed reference. Contact distances from different target references require separate labels when comparing trials.

For contacts against skin, freezing the target bone can leave the surface free to deform through weights on neighbouring bones. Keep the patch identities stable and evaluate their positions and normals on the current posed skin. Reference-position snapshots serve as diagnostics. Test this by moving a neighbouring joint while checking bone invariance, patch identity and actual surface movement. Compare contact distances against the application's evaluated mesh as a separate check; two queries using the same skinning backend establish internal consistency only. Label componentwise displacement and Euclidean displacement distinctly.

Validate surface normals independently of skin positions. Rotating rest normals with a blended skin transform can disagree with normals reconstructed from the deformed surface. Reconstruct each requested vertex from its complete incident-polygon neighborhood, including faces outside the contact patch; record the weighting rule and fail closed on degenerate geometry. Cache topology only, and query current coordinates for every posed evaluation.

Separate geometric accuracy from application arithmetic compatibility. If native normal comparisons fail near tiny faces, test an independent high-precision formulation and translation sensitivity before attributing the difference to the estimator. Preserve failed compatibility evidence and document any new validation criterion explicitly. Use the same versioned normal mode in the solver and fresh validator; keep physical contact bands and landmark identities unchanged.

Name frame axes by their construction. A calibrated joint-center-to-joint-center pronation axis can differ from the bone shaft. A desired hand-width axis derived from its normal and digit direction can differ from the target patch's PCA width. Record both when useful and avoid substituting one for another. A hidden digit in a reference provides no direct image evidence for its direction; distinguish authored aims from observed landmarks.

Fast sampled torso-clearance guidance can reach zero while exact skin crossings remain between unsampled regions. Measure that discrepancy by anatomical pair before relying on a seed score. Distinguish the bones fixing a contact target from the other limb coordinates held constant for convenience. If a released forearm remains in the wrong depth order, audit which free coordinates can repair that ordering before repeating local solves.

When wrist and pronation fits repeatedly reach their bounds, probe attainable palm frames at fixed shoulder/elbow configurations before repeating contact solves. Record the forearm axis, target hand-width axis, angular errors and bound hits. Define whether the digit measurement uses proximal landmarks or distal fingertips. Verify shortlisted orientations on posed skin and check their actual clearance. A finite grid and local search establish results only for the tested configurations; varying forearm geometry needs its own measurements. Keep Phase I active until every mandatory row passes, including contact and orientation, even after collision counts reach zero.

Distinguish a released-limb waypoint with disjoint projected forearms from a completed fold with verified ordering. Record an inactive overlap check explicitly. Require the intended overlap and anatomical occluder at final acceptance.

Test solver termination with an injected clock: a slow rejected trial can consume the budget while the trust radius remains large. Preserve explicit model failures and report budget expiry separately from genuine radius exhaustion, including final radius, minimum radius, elapsed time and trial count. Neither outcome proves anatomical impossibility. Final report aggregation must fail on missing fresh geometry measurements and must preserve a failing unrounded check when displayed rounding produces zero.

## Proposal consistency and derivative checks

When an exact gate adds clearance witnesses, rebuild the proposal linearization at the retained pose before another proposal. Reevaluate baseline and candidate on identical row identities. Record witness-store growth separately from returned insertion IDs and investigate mismatches. Compare aggregate deficits only on the same row set; preserve per-family measurements across growth events.

Preserve the originating source/target triangle pair, pose fingerprint and topology fingerprint for every generated witness. Deduplication can combine several origin pairs into one store key; retain all associations in a side table. Keep origin identity distinct from the closest triangle found during later queries. A replay must reproduce the gate, insertion order, keys and calibration before filling missing provenance. Query-domain dependence alone does not justify dropping constraints or restricting targets.

Require zero exact crossings independently of whether witness insertion returns new IDs. Duplicate witnesses, intentionally inactive seam rows or missing offender extraction can leave that list empty while a candidate still crosses. Test those branches through the actual runner, asserting the gate result at every accepted step. Include a nearby valid improvement and an initial crossing pose so the tests distinguish safe rejection, useful progress and an uncertified starting state. Inactive stored rows may legitimately be inert constants and omitted from returned active IDs; verify their actual model contribution before changing bookkeeping.

Align the Phase I proposal objective with its acceptance merit. A clearance cushion and a tolerance-based violation hinge can prefer different directions. Keep cushion slack as a separate diagnostic and preserve the physical acceptance thresholds. Test the actual solver with a discovered-clearance example and a saved linearization where an improving acceptance-merit direction exists.

When interpreting signed-clearance failures, separate margin shortages, negative local signs and independently established target containment. Whole-body winding along a segment can count the source region itself; a probe on its own skin or an adjacent seam cannot establish clear air or target penetration. Require valid off-surface guards and target-isolated evidence before strong containment or sign-artifact labels. Test the diagnostic classifier with invalid probes and verified positive controls. Preserve uncertain classifications rather than changing physical constraints from an unsupported diagnosis.

Finite-difference probes must stay within parameter bounds and divide by the actual signed displacement. Test interior, upper/lower bounds, narrow intervals, frozen coordinates and zero-width free intervals. On the real evaluator, compare several step sizes and signed directional predictions before selecting a stencil. Smaller steps can introduce numerical artifacts; local agreement at one pose does not establish accuracy elsewhere.

Store pose bytes and dtype/shape, ordered row and witness identities, reference/source fingerprints, bounds, free mask and stencil configuration with every derivative checkpoint. Compare file hashes with file hashes and array hashes with array hashes. Modification times, cross-pose correlations and matching one column do not establish every cached column's provenance. Separate exact identity checks from numerical reproducibility checks; define numerical comparison rules before testing and report derivative differences in their own units. If legacy provenance cannot be verified, retain that failed check and build a new identity-bearing model. Tiny numerical differences alone do not establish their cause or explain a large contact-model error.

Track active percentile samples and nearest-triangle identities when investigating contact-model errors. Discrete identity changes alone do not prove discontinuities in scalar distance or explain all prediction error. Keep exact coverage and percentile acceptance checks unchanged if introducing a separately versioned smooth proposal surrogate. Report angular and distance progress separately when a mixed-unit deficit improves.

Scalar percentile finite differences can select different samples in different coordinate probes, producing a misleading combined direction even when the later trial keeps its baseline active sample. Measure the selection-value contribution inside each stencil, then separate directional slope discrepancy, frozen-sample remainder and endpoint selection effects. Test a proposal predictor that linearizes every stable sample before applying the unchanged order statistic on held-out directions. A direction-specific secant replay does not validate a multidimensional predictor or authorize changing physical percentile and coverage gates.

Audit actual finite-difference endpoint plans for every free column. A coordinate extremely close to a bound needs a useful inward step; shrinking a central stencil to the tiny remaining clearance can produce a false zero derivative. Validate the requested full central steps where both fit, otherwise the inward step, and document genuinely narrow-interval handling separately.

A conservative proposal for the kth distance can bound the maximum of the baseline k nearest linearized samples with an epigraph variable. This bounds the predicted kth distance from above while preserving the exact physical order statistic for actual acceptance. Report proposal conservatism and separately version any proposal buffers. Refresh the sample model and its selected subset after an accepted pose change.

Separate exact input identity from derived floating-point reproducibility across numerical-library versions. If derived predictions need a comparison bound, register a justified arithmetic forward-error bound before testing; do not use a physical constraint tolerance or tune a threshold to observed differences. Preserve failed strict comparisons. Save actual measurements before diagnostic prediction assertions so an arithmetic mismatch cannot discard completed physical evaluations.

If floating-point candidate assembly leaves a coordinate outside an unchanged bound, preserve the original artifact and diagnose its representation. Any boundary canonicalization needs an explicit new input, exact changed-coordinate lineage, frozen-coordinate checks and physical replay equivalence before model reuse. Project future candidates to existing free-coordinate bounds before evaluation/persistence and use the actual resulting displacement in predictions.

For an infeasible local proposal, label immutable physical protections separately from auxiliary progress buffers. Diagnostic buffer ablations or scaling must retain all hard rows, frozen coordinates and anatomical bounds. Check zero-direction feasibility with only hard protections. A verified infeasibility certificate concerns the recorded local matrix and bounds; it does not establish nonlinear or anatomical impossibility. Feasible diagnostic directions still require unchanged actual improvement criteria and physical gates.

When retaining a new numerical baseline, recompute baseline-dependent contact and violated-witness floors even if row membership is unchanged. Keep the acceptance baseline distinct from a historical validation-domain center. A shifted local proposal box can reuse domain validation only when its actual endpoints remain inside the validated global domain and evaluator lineage is unchanged.

Fixed empirical buffers can make smaller trust regions less attainable. Compare the recorded buffered problem with hard-only zero-direction feasibility before spending more queries. A selectable buffer multiplier can restore proposal feasibility while retaining every hard floor independently; register its range, objective and retained fraction before nonlinear evaluation. Passing that LP establishes no nonlinear guard guarantee. Preserve actual rejected directions for targeted model-error diagnosis instead of repeating the same buffer and backtracking schedule.

Include near-active collision rows in held-out directional validation alongside contact objectives. Compare each row's signed prediction residual with its remaining physical slack and record the tested directions and magnitudes. Passing percentile/contact tests does not certify witness-row accuracy. After a smaller step recovers a previously lost row, preserve the measured narrow margin and refresh at the new pose before further proposals; no robustness claim follows from a single passing endpoint.

When isolating an experiment, replace only owned paths and explicit module names. Preserve external environment keys and physical-control identifiers verbatim. Preflight the actual executed helper configuration, bone count, weight signatures and source inputs; identical pose coordinates do not prove an identical producer. A new preservation manifest must include predecessor experiment outputs and external dependencies before the first write, excluding only the current experiment's authorized outputs.

Native capture must occur at the canonical preparation boundary. Array-based evaluators may intentionally hide native objects, and applying a pose may leave serialized pose metadata untouched. Preserve raw post-query checkpoints, then explicitly prepare visibility, helpers, actual parameters and serialization through the established export protocol before acquiring a fresh evaluated mesh. Validate physical query results, prepared native geometry and serialized metadata independently. A successful prepared capture does not retroactively pass a failed raw-state assertion.

Repeated cache returns do not establish evaluator reproducibility. Instrument actual geometry computations, pose applications and cache misses, then compare registered pose orders with current-owned in-memory caches isolated or invalidated. Keep persistent caches intact. Separate shared-scene order tests from independent-process replication; qualify conclusions by the tested poses and captured stages. Follow executed source substitutions when counting pose applications.

For precision diagnosis, reproduce the original primitive on identical archived operands before comparing alternative arithmetic. Separate input conversion, primitive output arithmetic and upstream geometry contributions with an explicit ordered decomposition, then propagate them through the original stencil operator. Signed contributions may exceed the total through cancellation. Widening already-rounded matrices or vectors cannot recover earlier precision. Capture pre-conversion operands and parent/inheritance operations before attributing residuals to a specific kinematic rounding step; diagnostic arithmetic never changes physical acceptance implicitly.

An algebraically equivalent native API need not reproduce the evaluator's arithmetic. For exact bone replay, capture original relative rest fields, calibration head coordinates, inheritance flags and channel matrices; pin the evaluator source to the installed build and preserve its operation order. Global rest-matrix translations or inverse-derived offsets may differ from the original stored operands. Validate native composition and matrix-to-channel conversions separately before propagating a precision counterfactual.

Raw marshalled code hashes can depend on compilation context and object-reference sharing. Preserve failed raw comparisons, reproduce the recorded source substitutions, filenames and materialization context, and compare recursive code fields alongside independent source fingerprints. Do not silently normalize semantic differences or treat numerical agreement as proof of source identity.

Observer preflight must follow each function's actual executed compilation context, including extracted-function compilation where used. Full-module compilation can change call opcodes relative to that boundary. A bounded passive frame observer can preserve code and global bindings when source injection cannot pass identity checks; verify those identities before and after measurement, test numeric-body and global-method mutations, and register callback and capture-size caps. Runtime globals recorded now cannot establish missing historical object identities. Distinguish captured Python operands from unobserved native storage and expression-internal intermediates.

Before replacing an inaccurate tangent with a nonlinear evaluator, register the new model class and validate the original arithmetic on archived inputs. Preserve earlier failed linear screens. Known-pose replay, separately computed family assembly, single-call integration and independent physical validation are different claims. Equal-and-opposite affine predictions cannot match same-sign measured changes at symmetric steps while the active sample stays fixed; this does not establish nonlinear or anatomical infeasibility.

For angular arithmetic disputes, archive complete normalized vectors, norms, dot/clipped inputs, transcendental outputs, degree conversion and final subtraction at production. Rounded reports, hashes, reverse-derived angles and later diagnostics cannot recover missing historical operands. A rigorous interval certificate applies only to its proven inputs and operation chain; a dot-product roundoff bound does not cover acos. Preserve strict-byte failures separately, keep physical tolerances unchanged and reject uncertainty that straddles a guard. Diagnose scalar kernels from saved operands rather than repeatedly recomputing geometry.

For saved-data precision counterfactuals, verify original endpoint replay before changing one named primitive. Record the alternative baseline offset and subtract each policy's own baseline when comparing directional responses. An unchanged alternative endpoint can still have a changed baseline-relative response. Ordered angle/axis or frame-component decompositions are conditional allocations, not unique causal percentages. Removing a primitive plateau does not establish a remedy: check downstream contact and clearance responses, and keep selected-feature analytic diagnostics separate from authoritative full-domain physical measurements.

## Technical references

Verify against the installed version:
- Blender Armature modifier: https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/armature.html
- Blender IK constraints: https://docs.blender.org/manual/en/latest/animation/constraints/tracking/ik_solver.html
- Blender Corrective Smooth: https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/corrective_smooth.html
- Blender BVH API: https://docs.blender.org/api/current/mathutils.bvhtree.html
- Blender Cloth: https://docs.blender.org/manual/en/latest/physics/cloth/index.html

Research figure-art, game, film and research-body-model workflows where relevant. Check licenses, platform support, runtime dependencies and measured resource use before adopting a tool.
