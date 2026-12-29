# Tern speaking in the station uniform

![Tern speaking with folded arms in station uniform, zero-based frame index 120 of the reviewed pilot](station/preview.png)

**[Watch the short wide pilot](station/pilot.mp4)** · **[Watch the matched close-up](station/close.mp4)** · [Full 240-recording station dialogue reel](station/station.mp4) · [Search and frame-step in the local player](station/index.html)

Tern keeps the reviewed face, uniform and folded-arm pose. In the matched 182-frame, 24 fps, 1280 × 720 `GIVE_FUEL` pair, a 2.5D face patch animates the speech while the head, torso and arms stay fixed. The folded-arm body remains fixed throughout. The physical reaction to the news remains open for review; no hero approval is recorded.

The embedded still is zero-based source frame index **120** of the tracked `pilot.mp4`, a natural mid-speech frame showing the face, uniform and crossed arms. It has no autoplay and loads directly from this repository.

## Review the result

- [Review status, reaction cues, synchronization checks and reel findings](station.md)
- [Search the complete reel](station/index.html) for any of its 240 recordings; the reviewed reel contains 88,355 frames.
- In the full reel, compare `commander-005` at 00:48.042 and `commander-018` at 03:18.417 for reactions to bad news. Judge the physical response in the reel.

## Rebuild the two views or synthesize new dialogue

The [portable build guide](../commander-build.md) documents the reproducible `GIVE_FUEL` pair and Linux `--say TEXT` workflow. The fixed-camera recipe rebuilds both short views byte-for-byte from tracked images, oral data, timed phones and rendering code, plus the original external Ogg. `--say` uses stock Flite to create fresh audio, timed phones and wide/close views on a dynamic timeline without that Ogg. Neither workflow rebuilds the complete station reel.

## Commander review guide

- [Asset and workflow map](../commander-map.md)
- [Tern portrait lineage and comparison](tern.md)
- [Earlier delivered portrait checkpoint](portrait.md)
- [Portrait landmarks](landmarks.md) · [Fir](fir.md) · [Larch](larch.md) · [Poplar](poplar.md) · [Rowan](rowan.md) · [Cypress and Carriage](cypress.md) · [fitting guide](fitting.md)
- [Commander transfer and motion study](../commander-study.md)

## Historical fold, motion and mouth experiments

The material below records earlier 3D rig, fold-release and oral experiments. Its candidate and rejection labels describe those specific historical tests. They do not describe or supersede the Tern station pair above. Existing section anchors are retained for citations.

<a name="mhr"></a>

The Commander needs to uncross his arms and speak. In the painting, his right fingers rest on his left biceps. In 3D, his right elbow sticks out on the **viewer’s left**, his wrist pinches and his hands pass through his arms as he lets go.

An earlier [speech test](#performance) stretched a thin membrane across his open mouth. The [later mouth interior](#interior) adds teeth and a tongue. The [tongue motion](#tongue) follows the sound roughly.

| Painting · target | Earlier model · MPFB | Guarded fold · MHR |
|:---:|:---:|:---:|
| [![Painted grip with four fingers visible on the right of the picture](images/concept.webp)](../../characters/races/commander/hero.png) | [![Earlier rig shows the other hand](images/fold-full.webp)](images/fold-full.webp) | [![Native fold with wrist pinched and right elbow flared](images/mhr-front-on.webp)](images/mhr-front-on.webp) |

**Questions for review**

1. In the [right arm test](#right-arm-proof), where would you move the shoulder to bring the elbow in while keeping the fingers on the surface?
2. In the [fuller build](#buff-transfer), which shapes would you keep from the 42° view? Where should the arm compress under the hand?
3. At [release steps 3 and 6](release.md#counts), which joint would you move first to clear the hands on the way out and back?
4. Where does the [new head](#combined) lose the likeness? Compare the [lip corner at frame 47](#mouth) with the seal at 201. Which still looks forced?

Please cite the view and sample or frame. Open any image for detail.

<a name="guide"></a>

| Review route | Sections |
|---|---|
| Two tests of the fold | [Right elbow and shoulder](#right-arm-proof) · [Muscular shape transfer](#buff-transfer) |
| Read the pose | [Guarded MHR](#guarded) · [Reference targets](#targets) · [Elbow control](#elbow) · [Trials](#trials) · [Release sweep](#release) |
| Follow the performance | [Concurrent motion](#performance) · [Mouth](#mouth) · [Interior](#interior) · [Tongue](#tongue) |
| Trace the earlier work | [Concept and dressed frame](#hero) · [Fold](#fold) · [Neck](#neck) · [Face](#face) · [Motion](#motion) |
| Inspect the evidence | [49 steps × 3 paths](release.md) · [168 paired frames](motion.md) · [Sources and research](#sources) |

## Two tests of the fold

**Keep B as the control.** The opening shows the guarded Momentum Human Rig (MHR) fold. B uses the [later head and deeper tuck](#combined) with the [selected ×1 rest shape](#trials). Its fitted upper arm and forearm measure **30.38 and 32.00 cm**. The default body measures 25.68 and 27.00 cm. Both tests keep B’s lengths and camera fixed.

Each pair counts two triangles that cross. The raw mesh starts with **103 oral pairs** in neutral. B’s hold has 204 pairs: 103 in the mouth and 101 elsewhere. Both tests precede the [separate oral correction](#performance).

<a name="right-arm-proof"></a>

### Right arm: does raising the elbow bring it in?

**The lift matches the shirtless elbow height. At y = 560 the arm still sits 73 px too far left.** Follow the Commander’s right arm from the shoulder on viewer left to the fingers on viewer right.

[![Shirtless and dressed targets beside B, lift and lift plus inward movement, with right arm traces below](images/right-arm-proof.webp)](images/right-arm-proof.webp)

**Read the lower row.** Gold traces visible skin or clothing. Blue marks estimated shoulder socket, elbow and wrist centers. Mint marks rig joints. The white square marks the lowest skin near the elbow. On the clay the white line shows the horizontal gap. The clay overlays use the shirtless target.

Both drawings share a 66 px eye span. Coordinates are full-image pixels, x right and y down. The shirtless low point is **(353, 630)**. The dressed one is **(357, 644)**, close to B in height. At y = 560 their outer edges sit at x = **305** and **297** respectively.

| Hold | Low x | Low y | Axis x at 560 | Skin x at 560 | Outline MAE | Pairs | Grip points |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 307.2 | 644.8 | 280.6 | 232.7 | 62.67 | 204 | 66 |
| Lift | 305.1 | 630.2 | 274.9 | 232.0 | 61.06 | 207 | 69 |
| Lift + inward | 396.1 | 632.2 | 358.0 | 309.5 | 8.15 | 1478 | 8 |

**Height at fixed reach.** The lift holds the elbow joint at x = 268.9 and raises it from y = 592.5 to 576. The low point still falls 48 px left of the shirtless mark.

**Shoulder angle.** B’s shoulder cap sits 30 px below the painted cap, yet its socket sits 23 px above the estimated socket. At y = 560 B’s outer skin misses by 72.3 px. Even the shoulder-to-elbow axis lies 24.4 px outside the traced skin. The estimated axis there is x = 358.5.

**Cost of moving inward.** Outline MAE is the mean absolute horizontal error in pixels against the same shirtless edge on nine rows from y = 460 to 620. The compound move brings the elbow to (358, 576) and cuts that error to 8.15 px. Even after adjusting the grip, 408 right-hand and 426 left-hand vertices end up inside the opposite upper arms. Only 8 of 158 right finger pad points face the left upper arm within 0–2 mm. Reject this hold. These are still poses.

**Length remains uncertain.** B’s equal upper arms project to 259 px on his right and 189 px on his left. The shirtless joint estimates give 204 and 192 px. Perspective and hidden depth allow different wrist positions at the same reach. One view leaves the need for shorter bones unresolved.

**Is the arm too thick?** At 45% of the distance from shoulder to elbow, B’s right upper arm projects to **125 px**, compared with **139 px** in the shirtless painting. At 32% of the distance from elbow to wrist, the forearm projects to **127 px**, compared with **102 px** shirtless and **115 px** dressed. The upper arm looks narrower than the target here. The forearm near the elbow may be too thick.

These widths come from cuts across the posed arm, perpendicular to the estimated limb axes. Overlap hides part of the forearm boundary. The neutral widths in the next test use different stations and measure the mesh directly.

Within this historical study: [fuller-arm transfer](#buff-transfer) · [reference traces](#targets) · [guide](#guide)

<a name="buff-transfer"></a>

### Muscular shape transfer: can the fuller arms bend?

**Keep the fuller shape for study. Reject the fold.** At 42°, look for a deeper chest and a rounder back of the upper arm. In the hold the forearms still cross high, the wrist pinches and few fingers show.

[![Anny, B and fuller neutral bodies from front and 42 degrees, followed by folded comparisons and paired motion samples](images/buff-transfer.webp)](images/buff-transfer.webp)

**Top:** muscular Anny in neutral, B, then the transfer. **Middle:** the painting and an older dressed study beside matched holds. **Bottom:** B above the transfer through release, return and a new bend.

The test maps arm cross sections and chest relief from Anny’s neutral mesh onto B, exaggerating the muscle contours. It adds the shape to B’s resting mesh **before pose corrections and skinning**. B keeps its joints, weights, hands and motion. A fixed mask protects the grip area: 21 left upper arm vertices within 16 mm of the held right hand. The mask tapers and mirrors across the neutral body, then follows the same skin points through every pose.

| Body | Upper cm | Forearm cm | Chest relief mm | Held span px | Pairs | Inside | Grip points |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 10.69 | 10.32 | 35.4 | 577 | 204 | 50 | 66 |
| Transfer | 12.52 | 11.21 | 51.2 | 608 | 422 | 142 | 66 |

**Neutral.** The first three columns of measurements come from the skinned body at rest. The widths are taken 53% down the right upper arm and 33% down the forearm.

**Fold.** Compare the remaining columns at the same hold. The painted span at y = 490 is **540 px**. Both bodies keep 66 grip points, yet the fuller body adds 75 left-hand and 50 right-hand crossings with the torso. “Inside” counts vertices inside another region, once per region. Seams can affect that count.

**Motion.** Both bodies have 103 pairs in neutral and 104 when open. Across **25 paired poses**, peak crossings rise from 208 to 536. Clearance between samples remains untested. The fuller build needs its own shoulder, elbow and hand placement before another release test.

[Right arm](#right-arm-proof) · [Earlier shape trials](#trials) · [Release sweep](#release) · [Guide](#guide)

<a name="guarded"></a>

## Native MHR: folded arms

Read left and right as the Commander's own sides. His **left** forearm crosses in front. His left hand should disappear behind his right upper arm. In the guarded fold, **44%** of the projected hand, including the wrist, remains visible. The right fingertips approach the other arm, but the wrist looks squeezed and the right elbow projects too far to the viewer's left.

The opening comparison uses the painting and two clay renders at their original proportions. The guarded rig uses level of detail 1, the base face and plain clay. It tests the fold. See the [later head and tuck](#combined) for the likeness trial.

[![Registered fold: native corrections on, off, then earlier MPFB](images/mhr-comparison.webp)](images/mhr-comparison.webp)

**Registered reference sheet.** Read across: native A, native B, earlier MPFB. The registration guide uses the eye midpoint and a 66 px eye span. Alignment is approximate, especially for the earlier framing.

### Hold the pose fixed and switch the correctives

Pose correctives change the skin as joints bend. Each pair shows **on at left, off at right**. The A/B labels here apply to this switch. The [arm tests](#right-arm-proof) use B for the fitted body with corrections on.

[![Front view with correctives on and off](images/mhr-front.webp)](images/mhr-front.webp)

| Quarter · 42° | Profile · 90° |
|---|---|
| [![Quarter comparison of elbow and wrist](images/mhr-quarter.webp)](images/mhr-quarter.webp) | [![Profile comparison of chest clearance](images/mhr-profile.webp)](images/mhr-profile.webp) |

Turning correctives on reduces intersecting triangle pairs across nine monitored contact combinations from **263 to 0**. A wider check still finds **230**: 115 within non-arm tissue, 67 in the elbow region, 32 between the left upper arm and non-arm tissue, 14 inside the left hand and 2 inside the right upper arm. The counts describe discrete poses. Each check covers a particular set of surfaces.

**Four still samples:** neutral, held fold, 57% release, return to the fold. Compare the same column across strips. The separate [MPFB motion](#motion) uses another rig.

Correctives **on**

[![Four guarded poses with native correctives](images/mhr-motion.webp)](images/mhr-motion.webp)

Correctives **off**

[![Same four poses with correction disabled](images/mhr-motion-off.webp)](images/mhr-motion-off.webp)

<a name="targets"></a>

## Reference targets: which hand should show?

[![Aligned body target, clothed target and earlier clay](images/comparison.webp)](images/comparison.webp)

**Left to right:** [shirtless body target](../../characters/races/commander/hero_shirtless.png), [clothed projection](../../characters/races/commander/hero.png), previous MPFB clay. Both drawings show the right fingers on image-right. The clay exposes the left hand on image-left. Its fold exits 44 px lower than the body target and the front forearm measures 74 px across versus 115 px. The eye openings provide only an approximate scale for the clay.

[![Skin contours, overlap, finger paths and enlarged grips on both targets](images/overlay.webp)](images/overlay.webp)

**Hand detail.** Trace the right arm from the shoulder on image-left to the fingers on image-right. The little fingertip is partly covered. Eye locations, contours, exposed digit paths and nail centers are visible. Wrist centers, palm position, pressure, hidden contact patches and depth are estimates. A single projection leaves several plausible 3D solutions.

<a name="elbow"></a>

## Elbow control: how much can a corrective move?

[![Base left elbow off, on and displacement map](images/elbow-control.webp)](images/elbow-control.webp)

This control fixes the native left elbow bend at **1.2 radians** with identity and expression at zero. The maximum displacement between corresponding vertices anywhere on the model is **18.76 mm**. The map shows where the corrective acts. The base body leaves Commander likeness and grip quality untested. [Control method](../commander-mhr.md) · [Pinned recipe](../../recipes/people/commander-mhr.json) · [Review guide](#guide)

<a name="trials"></a>

## Trials: face, physique and contour

Each trial changes a different part of the problem. Compare within a row first. A selected shape can still carry a failed pose. Pixel errors depend on the camera, and each contact count depends on the surface pairs tested.

<a name="combined"></a>

### Combined fold: art, guarded and new head + tuck

[![Original art, guarded fold and shorter jaw with deeper tuck, including angled views](images/combined-trial.webp)](images/combined-trial.webp)

Compare the jaw and fingertips in the front row, then inspect the quarter views. The shorter jaw comes closer to the portrait. The fingertips recede and the wrist still pinches. At the hold, crossings fall from 230 to 204. **Still candidate only.**

The first attempt to fade the new pose into motion introduced left-hand/torso crossings. The repaired path cuts their peak from 19 to 0, while the elbow peak rises from 62 to 65 across the wider audit of 49 knots and 94 outbound probes. Other limb/torso collisions remain. The quarter view can hide contact, and gaps between probes remain untested. [Open the matched motion closeups](images/combined-motion.webp) · [Inspect every saved pose](release.md#new)

### Shape, face and expression

| Comparison | What changed and what survives |
|---|---|
| [![Rest anatomy at several strengths, neutral through release](images/rest-anatomy.webp)](images/rest-anatomy.webp) | **Rest anatomy · selected ×1 layer.** The shoulder cap and chest gain definition in neutral. This sheet holds the combined-trial fold fixed. Selection covers the shape alone. Wrist pinch, finger exposure and motion remain open. |
| [![Narrow fold against the combined pose](images/anatomy-fold.webp)](images/anatomy-fold.webp) | **Anatomy-fold · reject.** Narrowing the projected arm span improves one edge but lifts the viewer-right shoulder. Visible left hand falls from 35.5% to 31.7% and crossings rise from 204 to 232. The ×1 shape stays. |
| [![Reference, guarded, new head and bounded ICT with blink and jaw tests](images/head-fit.webp)](images/head-fit.webp) | **Face shape.** Front root mean square error falls from 9.89 to 1.72 px; held-out error falls from 2.44 to 0.87 px. Check the soft cheeks, blank eyes, lid seam and mouth interior. Speech and rigid teeth still need validation. |
| [![Exterior lid closure and internal mouth failures](images/expression-witness.webp)](images/expression-witness.webp) | **Expression witness · partial blink improvement.** Full blink shrinks the exterior lid gap from about 10.49 to 0.47 mm. It leaves 103 internal oral pairs and one flipped normal. The separate jaw case clears seven pairs but retains 73 flipped normals, three new. Reject for speech and jaw use. |
| [![Front and quarter facial identity channels against the concept](images/identity-diagnosis.webp)](images/identity-diagnosis.webp) | **Identity diagnosis.** Compare face roundness as only selected identity channels vary. The clay omits texture, hair and lower-arm or finger overlays. |
| [![Guarded and refit bodies, neutral and in the identical fold](images/physique.webp)](images/physique.webp) | **Physique.** Only the first 20 identity terms vary. Image sections guide width; depth and muscle relief remain inferred. The lower comparison holds one fold fixed across identities. |
| [![Matched illustration and clay with contour and nail traces](images/fold-diagnosis.webp)](images/fold-diagnosis.webp) | **Fold diagnosis.** Read with the fixed-pose identity comparison above. At y = 560 the clay elbow extends about 74 px too far left. Visible fingertips sit high and left, and the index tip disappears. This test covers one pose. |
| [![Native Anny neutral and approximate fold beside guarded and refit MHR](images/anny-study.webp)](images/anny-study.webp) | **Anny native comparison · reject.** An isolated native run adds 614 crossing pairs above the 598-pair neutral baseline in an approximate fold transfer. It leaves contact and motion unresolved. |

### Reach, grip and release

| Comparison | Result |
|---|---|
| [![Target contour, guarded fold and fitted outline](images/contour-fit.webp)](images/contour-fit.webp) | **Contour fit.** Right elbow error improves by 1.46 px and still measures 72.43 px. The visible finger paths and hidden hand miss their targets. |
| [![Guarded, contour, reach and contact endpoints](images/reach-fit.webp)](images/reach-fit.webp) | **Reach fit.** The reach and contact endpoints both fail concealment. The tested poses show a conflict between objectives. A different solution may exist. |
| [![Guarded, reach, best tuck, deeper tuck and contact](images/tuck-fit.webp)](images/tuck-fit.webp) | **Tuck fit · partial recovery.** The best tuck leaves 39.01% of the left hand visible and 204 crossing pairs. It misses the digit-path requirement of less than 25 px. The forearms still do most of the masking. |
| [![B beside a four percent longer forearm at hold, grip and release](images/bind-reach.webp)](images/bind-reach.webp) | **Bind reach · B versus F+ 4%.** Adding 12.8 mm per forearm gains two opposed pads at the step-2 hold. Both hands enter opposite upper arms during release. Reject F+ and retain B at its fitted lengths. |
| [![Shoulder and armpit constraints in art and B at front and 35 degrees](images/girdle-diagnosis.webp)](images/girdle-diagnosis.webp) | **Girdle diagnosis.** At y = 560 the projected axis already lies 24.35 px outside the desired skin. Chest interference appears on the other side. The right armpit seam limits the earlier path almost immediately. This inspection leaves B, its binding and body unchanged. |
| [![Baseline, depressed shoulder and bilateral fit with fade samples](images/girdle-path.webp)](images/girdle-path.webp) | **Girdle path · trial 74.** Gains 0.604 px against 72.268 px outer error. A brief fade passes sampled family, containment, ordering and overall stretch checks. A four-knot fade fails. Local wrist and armpit strain rise slightly. Every bilateral retarget misses a hold check; the flare persists. |
| [![B and hand glide across release and return, with wrist detail](images/hand-glide.webp)](images/hand-glide.webp) | **Hand glide · reject.** After fixing bend-limit indexing in this isolated trial, the unchanged hold still leads into left-hand penetration of the right forearm. Peak pairs rise from 208 to 336. The saved release paths stay unchanged. |
| [![Linear and staged release at matched front and quarter steps](images/staged-release.webp)](images/staged-release.webp) | **Staged release.** Over 49 integer poses at 0° and 42°, all crossings fall from 23,694 to 7,304 and tracked pairs from 23,514 to 6,898. Peak edge stretch increases. Inspect the [full comparison](#release). |

<a name="release"></a>

## Release sweep

[![Guarded hold, outbound motion, release and mirrored return](images/sweep.webp)](images/sweep.webp)

**Direct interpolation fails early.** The held fold has 230 crossing pairs. Samples **3 and 6** both reach 858 total. Sample 3 has 845 tracked pairs; only sample 6 reaches 858 tracked. The sweep above uses zero-based indices 2 and 5. The slider starts at 1.

[![Three paths in rows, with front and quarter pairs at hold, early peak and release](images/release-key.webp)](images/release-key.webp)

**Read across:** held 1, early 6, released 25. Each pair shows front then 42° quarter. **Read down:** compare both candidates directly with the same guarded linear baseline.

| Mode and full sequence | All pairs summed | Tracked pairs summed | Peak edge stretch |
|---|---:|---:|---:|
| [Baseline linear](release.md#baseline) | 23,694 | 23,514 | 2.600× |
| [Staged candidate](release.md#staged) | 7,304 | 6,898 | 2.967× |
| [New head + tuck](release.md#new) | 7,172 | 6,844 | See [closeups](images/combined-motion.webp) |

These totals sum the 49 displayed samples. The [combined-motion audit](#combined) also probes between knots. Its elbow peak uses a wider sample set. Separate face diagnostics rise from 308 to 314 blink intersections and 127 to 134 jaw intersections. These counts describe distinct tests. **Every path retains collisions.**

[Step through all three modes and read each count](release.md#counts) · [Back to trials](#trials) · [Guide](#guide)

<a name="performance"></a>

## Performance: concurrent release and speech

The corrected replay combines the B body path with the ×1 rest shape, head turn and simultaneous face channels. The 201-frame study runs at 24 fps with the original voice. The body follows the saved poses from frames 25 to 169. Full release lands at **97**.

| Film frames 47, 97, 200, 201 | Concurrent test and measured failures |
|---|---|
| [![Front, 35 degree view and face at four performance frames](images/concurrent-film.webp)](images/concurrent-film.webp) | [![Raw and corrected head intersections, lip gap and body counts](images/concurrent.webp)](images/concurrent.webp) |

**Reject for animation.** At frame 47 the oral correction reduces raw head pairs from 40 to 2. It increases them from 101 to 133 at 200 and from 101 to 182 at 201. The oral surface stretches into a striped web and the open mouth lacks depth.

| Shoulder-path bridge · failed | Oral contact · isolated improvement |
|---|---|
| [![B to inward bridge and clearance samples](images/shoulder-path.webp)](images/shoulder-path.webp) | [![Lip banks and connected oral web after correction](images/oral-contact.webp)](images/oral-contact.webp) |
| The inward bridge worsens projected visibility between endpoints. The elbow flares and the leading arm sits high. Sampled clearance leaves the intervening path uncertain. | The isolated correction clears sampled head pairs, including all 103 at rest. The connected web stays strained, speech warnings persist and the combined performance fails at the three frames above. |

[Follow the dental correction](#mouth) · [Compare the fitted interior](#interior) · [Return to trials](#trials)

<a name="mouth"></a>

## Mouth: oral attachment and closing pressure

[![Pressure replay at the corner crossing and final seal](images/cavity-pressure-film.webp)](images/cavity-pressure-film.webp)

**Frames 47 and 201.** Left: corrected web. Middle: recessed lining with separate upper and lower dental supports. Right: approximate sagittal cutaway and enlarged front. Only the cutaway undoes head turn and clips at face center. The study keeps the ×1 B identity, native topology and corrected poses. The 201-frame replay at 24 fps retains the voice; exact audio sync remains unverified.

| Pressure response | Attachment at 1, 161 and 201 |
|---|---|
| [![Corrected pressure with original web retained for comparison](images/cavity-pressure.webp)](images/cavity-pressure.webp) | [![Rest, open and closing views of the attachment](images/cavity-study.webp)](images/cavity-study.webp) |
| **0 moving dental contacts** across 610 poses including dense closing samples. The test excludes 2,412 inherited rigid overlaps within the arches. Some gum and root embedment is intentional. Crown and neighboring tooth overlaps remain defects. | Lower teeth are hard to read. The bright faceted floor looks empty and lacks a visible tongue. Before pressure correction the attachment has 103 skin and lining crossings at frame 201. The pressure correction clears them. Reject for animation. |

| Two causes of crossing | Arm reach experiment · keep B |
|---|---|
| [![Channel removal tests at the lip corner and final seal](images/press-isolation.webp)](images/press-isolation.webp) | [![B and W arm rotation and exposure at hold and release](images/reach-rotation.webp)](images/reach-rotation.webp) |
| Closing pressure is necessary and sufficient for the recorded crossings at 199.5–201. At 47, funnel plus pucker reproduces the corner crossing independently of pressure. Removing either can clear those IDs. The striped membrane belongs to the earlier web comparison. | W shifts the elbow contour slightly. Exposed left hand falls from 1,857 to 1,768 px². The elbow still flares, the high forearm leaves a crease and two clear fingers, and every W route fails motion or contact checks. The result covers the tested routes only. |

[Performance](#performance) · [Interior](#interior) · [Tongue](#tongue)

<a name="interior"></a>

## Interior: fitted sockets and jaw-bound tongue

[![Film frame 161 with pressure before and oral interior after, face above detail](images/oral-interior-film.webp)](images/oral-interior-film.webp)

**Frame 161.** Pressure on the left, oral interior on the right. The replay synchronizes full face and mouth detail. This layer keeps all **32 teeth**, adjusts socket spacing and gives the low, flat blade a shaped tongue and continuous floor. Both follow the mandible rigidly. Independent flex, phoneme motion, swallowing and palate contact remain outside this test.

[![Pressure and interior at rest 1, open 161 and press 201 with inspection section](images/oral-interior.webp)](images/oral-interior.webp)

**Read down:** Pressure, fitted interior, approximate section by triangle center. The cut shows a surface inspection. Across 610 evaluations, the layer records **0 unintended oral contacts**, excluding 2,069 embedded root pairs at bind. Open gum boundaries and continuous clearance remain unverified. [Bind reach](#trials) · [Pressure](#mouth) · [Performance](#performance)

<a name="tongue"></a>

## Tongue: movement relative to the jaw

| Original-voice film · frame 12 | Matched still · frame 12 |
|---|---|
| [![Moving jaw and audio-driven tongue compared with jaw follow](images/tongue-motion-film.webp)](images/tongue-motion-film.webp) | [![Tip lift and forward travel against a fixed root](images/tongue-motion.webp)](images/tongue-motion.webp) |

The recording envelope and spectrum drive approximate motion without phoneme timing. Both front views retain the head turn, moving jaw, camera, clay and lighting. The lower section holds the mandible still. Trace the tip lifting and advancing from **amber** (jaw-following control) to **mint** (moving tongue). The root and floor stay fixed relative to the jaw.

All 610 reconstruction hashes match the pinned interior inputs. Another 192 stress samples use the same fixed floor. Anatomical speech accuracy, palate contact, continuous clearance, coplanar contact and containment through open posterior gum boundaries remain unverified. [Interior](#interior) · [Pressure](#mouth) · [Guide](#guide)

<a name="hero"></a>

## Earlier work: concept, dressed frame and folded clay

| Original concept · reference | Dressed frame · earlier stage | Folded clay · newer MPFB transfer |
|---|---|---|
| [![Painted portrait](images/concept.webp)](../../characters/races/commander/hero.png) | [![Textured Commander speaking in uniform](images/speaking.webp)](images/speaking-full.webp) | [![Untextured continuous transfer at the fold](images/fold.webp)](images/fold-full.webp) |
| Painted color and costume | Clothing and surface at speech frame 161 | Silhouette, grip and skin continuity |

The matched 4:5 crops run from head to waist. Inspect the crops at source size: [concept](images/concept.webp), [dressed](images/speaking.webp), [clay](images/fold.webp). The earlier gallery calls the continuous MPFB transfer the **new rig**. The [native MHR study](#guarded) follows that work. The dressed speaker, transfer and native trials are separate builds.

<a name="fold"></a>

## Fold: from self-hug to arms clear of the torso

| Earlier rig · self-hug | Continuous transfer · folded pose |
|---|---|
| [![Self-hug front](images/old-arms.webp)](images/old-arms.webp) | [![Transfer front](images/fold.webp)](images/fold-full.webp) |
| [![Self-hug quarter](images/old-arms-quarter.webp)](images/old-arms-quarter.webp) | [![Transfer quarter](images/fold-quarter.webp)](images/fold-quarter.webp) |

Front above, quarter below. Each row compares the same instant. The side angle reveals the space between arms and torso. The visible hand appears on the wrong side of the silhouette. Compare the [finger traces](#targets).

<a name="neck"></a>

## Neck: failed bridge and continuous mesh

| Earlier assembly · broken join | Continuous transfer · same fold |
|---|---|
| [![Front break between head and torso](images/broken.webp)](images/broken.webp) | [![Continuous neck from the front](images/fold.webp)](images/fold-full.webp) |
| [![Quarter view of failed join](images/broken-quarter.webp)](images/broken-quarter.webp) | [![Continuous neck from the quarter](images/fold-quarter.webp)](images/fold-quarter.webp) |

Compare the front pair at the throat, then the quarter pair at the shoulder. The [cut-and-bridge assembly](../human-assembly.md) passed its boundary check and failed visual review. The [continuous transfer](../human-transfer.md) fits the face onto the body surface. Its audit found zero open or nonmanifold edges and preserved 53 expression keys.

<a name="face"></a>

## Face: donor head and integrated head

[![Concept face detail](images/face-concept.webp)](../../characters/races/commander/hero.png)

**[Face concept crop](images/face-concept.webp).** Follow the brow, cheek and chin from the painted crop to the [fitted donor](../human-face.md) and the integrated clay.

| Front | Quarter | Profile |
|---|---|---|
| [![Donor front](images/donor-front.webp)](images/donor-front.webp) | [![Donor quarter](images/donor-quarter.webp)](images/donor-quarter.webp) | [![Donor profile](images/donor-profile.webp)](images/donor-profile.webp) |
| [![Integrated front](images/head-front.webp)](images/head-front.webp) | [![Integrated quarter](images/head-quarter.webp)](images/head-quarter.webp) | [![Integrated profile](images/head-profile.webp)](images/head-profile.webp) |

**Top:** source head alone. **Bottom:** head integrated with the Commander. The fitted landmark mean gap falls from 4.70 to 2.94 mm. Likeness still needs visual judgment.

| Left blink | Right blink | Jaw open |
|---|---|---|
| [![Left eye closes](images/blink-L.webp)](images/blink-L.webp) | [![Right eye closes](images/blink-R.webp)](images/blink-R.webp) | [![Jaw isolation](images/jaw.webp)](images/jaw.webp) |
| **Funnel** | **Turn · yaw only** | **Stress · yaw, blink and jaw** |
| [![Lips funnel](images/funnel.webp)](images/funnel.webp) | [![Head turns alone](images/turn.webp)](images/turn.webp) | [![Combined pose](images/stress.webp)](images/stress.webp) |

The isolated blink reaches 94.2% closure and jaw opening changes lip gap by 27.15 mm. Compare each move with the stress frame. Combined keys can hide eye and mouth-part intersections.

<a name="motion"></a>

## Motion: paired clay views and earlier speaking clip

[![MPFB frame 48 poster, front and quarter together](images/motion-poster.webp)](images/motion-poster.webp)

**Frame 48 · held fold.** The synchronized MPFB demonstration puts front and quarter cameras in one movie. [Step through all 168 frames](motion.md) at 24 fps or [jump to frame 48](motion.md#hold).

| Historical MPFB motion study · frames 1, 48, 104, 158 | Earlier dressed MPFB speaker · frame 161 |
|---|---|
| [![Neutral, hold, head turn and open arms](images/current-film.webp)](images/current-film.webp) | [![Dressed speaker from the separate recording](images/speaking-film.webp)](images/speaking-film.webp) |
| Separate motion test built from a calibrated transfer. Watch the fingertips on approach and the jaw on the turn. | [Existing speaking movie with audio](../../characters/commander/speech/Commander_Speaking.mp4). Independent timing, 182 frames. Use the costume and expression for reference. |

The left hand stops about 38 mm short of the right upper arm. The right hand overlaps the left forearm in 21 polygon pairs already present at the hold. The wrists stay fixed and the fingers stay open through half the fold. Jaw lag reaches about 14 mm. The motion audit detected no additional non-adjacent crossings beyond that baseline.

<a name="sources"></a>

## Sources and research

1. **MPFB and face transfer.** The [working scenes](../../characters/commander/source), [Commander assets](../../characters/races/commander), [body method](../human-body.md) and [historical reviews](../../characters/commander/reviews) give the starting point. The [Commander study](../commander-study.md) separates the rejected bridge, fresh full-image transfer and independent [motion run](../human-motion.md). Shoulder, elbow and wrist detections come from image landmarks. Segment lengths and hidden depth depend on priors. The second character control failed pose detection. Generalization remains open.
2. **Native comparison.** The [MHR control](../commander-mhr.md) pins v1.2.2 assets and a CPU reference run. The guarded hold, independent identity and reach tests, selected rest layer, concurrent replay and oral experiments extend that comparison. The control reproduces the simple elbow test. The experimental rigs and recordings remain outside this review.
3. **Corrective research.** The [human system research note](../human-system-research.md) describes Stick Man geometry exports and the corrective routines in scoundrill-geometry. A useful test here would take a posed wrist sculpt, invert the known skin transforms, capture a delta, then reapply and measure reconstruction error. That requires weights, joint transforms, a known posed mesh and a chosen activation rule. Public evidence for automatic rig recovery from this painting remains limited. Check the neutral pose and replay deep bends after export because the MHR exporter omits pose correctives.

The illustrations preserve the review's crops, original plates, saved slider views and selected frames from six films. Open a plate for its native pixel dimensions. The tuck-fit card supplies the complete 2,000 × 1,680 study plate; its separate zoom copy was missing. Numbered sequence sheets use the recorded order. All reported measurements come from the corresponding study or review readout.

[Back to the comparison](#mhr) · [Review guide](#guide) · [Repository](../../README.md)
