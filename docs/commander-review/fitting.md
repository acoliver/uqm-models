# Fit and review the Commander portrait

The [current speaking result](station.md) is Tern in uniform with folded arms. This page covers separate static portrait fitting evidence.

Start each fit from [Carriage](portrait.md). Use Yarrow as the visual control. Cypress (`3618361`) is a static checkpoint with [stills shared for review](cypress.md). Both reviewers saw a smoother neck and better integrated ears in the rear view. They differed on hair movement. The underlying study and rig evidence remain private; this portrait is not a game replacement. The [motion trials](README.md#mhr) use earlier geometry.

## Run the 101 portable tests

Start both Bash examples at the `uqm-models` repository root. This one uses the project virtual environment and [tracked modules](../../tools/human_face/). It needs no private inputs or `study_fit` import.

```bash
(
  set -euo pipefail
  export TMPDIR="$PWD/scratch/human-lab/pose-system/repair/model-study/facet/cache"
  export HOME="$TMPDIR" NUMBA_CACHE_DIR="$TMPDIR/numba" XDG_CACHE_HOME="$TMPDIR"
  export PYTHONPATH=tools OPENBLAS_NUM_THREADS=1
  mkdir -p "$NUMBA_CACHE_DIR"
  nice -n10 ../3d/venv/bin/python -B -m unittest \
    tests.test_{portrait_fit,hair_border,cervical,pinna,strand_contacts,portrait_review} \
    tests.test_{facial_planes,swept_hair,orbit_material,head_form,portrait_groom,portrait_material,section_fit}
)
```

## Fit the two poses once

Keep Carriage’s topology, vertex order and world coordinates (mm, +Y up, +Z forward). Align the pupils with the [original painting](../../characters/races/commander/hero_shirtless.png), crop `(423, 0, 686, 305)`. Its 66 px eye spacing represents 64.16 mm in this registration. Compare at the original 263 × 305 scale and at native render size. A different head needs its own registration, scalp chart, masks and landmark values.

This read-only example uses `sh py` from `facet` after the private run below. Set `FACET_MESH` to the audited NPZ. It compares the fit with the saved mesh before reconstructing the groom.

```python
import os
from pathlib import Path
import numpy as np
import sculpt
from human_face import cervical, facial_planes as fp, pinna, swept_hair

with np.load('../carriage/cache/o.npz', allow_pickle=False) as source:
    carriage = dict(source)
with np.load('../pymomentum/bounded/bounded.npz', allow_pickle=False) as bounded:
    face_tags = bounded['face_tags']
ear = pinna.DEFAULT
fitted = fp.apply(carriage, sculpt.rest(), face_tags, ear=ear, neck=cervical.COMMANDER)
mesh_path = Path(os.environ['FACET_MESH'])
with np.load(mesh_path, allow_pickle=False) as saved:
    assert set(saved.files) == set(fitted)
    for key, array in fitted.items():
        np.testing.assert_array_equal(saved[key], array, strict=True)
groom = swept_hair.style(mesh_path, ear=ear)
```

- **Scope.** Preserve all ten arrays, their shapes and dtypes. Only `neutral_mm` and `trial_mm` (held) may change. Every incident face of a movable vertex must already carry tag `T`. Intersect that mask with `abs(x) < 110 and y > 1405 and (abs(x) < 69 or y > 1510)` in **both** source poses. Within it, restrict edits to each pose’s active cage. Keep the central nose, mouth and chin fixed. Check each eye region exactly: `19 <= abs(x) <= 43`, `1620 <= y <= 1630`, `z > 95`.
- **Solve order.** Fit neutral first, then held. L-BFGS-B balances target displacements, differences between neighboring displacements and edge strain. The held solve uses guarded rest, Carriage neutral and the freshly fitted neutral as separate length references. Change controls and solve again rather than moving vertices after relaxation.
- **Jaw and neck.** Sienna locked `y < 1555 and z > 43`; its historical width checks included a half-width under 59 mm at `y=1516`. The experimental cervical field admits a lateral jaw-corner exception. Cypress at `y=1516` measures 60.56 mm neutral and 60.52 mm held, outside that historical width range. It tapers the anterior ramus and widens the neck along the sternoclavicular-to-mastoid path. Both section curves end at zero with zero slope. Supplying `neck` disables the old insertion; layering both creates a width spike. Measure the new sections in both poses.
- **Ear.** Pass the same landmarks to `pinna.field`, `orbit_material.Portrait` and the groom. Center, tilt and radii register one cartilage surface for helix, forked antihelix, concha and tragus. Check the free lobe below its attachment and inspect fold shading with yaw-corrected normals. Crossfade plate and posterior retraction: adding 2 and 3 mm spent 5 mm against a 3 mm budget. Vary one control at a time and check for displacement or shading outside its region, including the opposite ear.
- **Hair.** Sample roots by triangle area with seed `84953`. Preserve triangle IDs and barycentric weights as the primary, wisp and tip layers bend. Group scalp streamlines, then lift the returning center crest along the scalp normal toward an 8 mm offset. Guide short locks back along `pinna.rim_height`; bound the rear height sample so the tips keep distinct tangents. Taper redirected widths and fiber ends. Recompute lift after resampling and reject whole crossing strands. Count survivors by region: rejection can erase a lock. Restrict the crest correction to selected nonroot samples; even a small smooth correction applied everywhere moved unrelated strands.

## Build a private comparison

The local `sh py` wrapper requires the retained study tree, renderer, rig, registered guides and existing Yarrow views. Choose three fresh, distinct lowercase alphanumeric labels for every attempt. The preflight checks inputs, output paths and the separate key before `make`. **Audit is mandatory before render.**

```bash
(
  set -euo pipefail
  export TMPDIR="$PWD/scratch/human-lab/pose-system/repair/model-study/facet/cache"
  cd scratch/human-lab/pose-system/repair/model-study/facet
  mesh=fit01 images=look01 batch=panel01
  for label in "$mesh" "$images" "$batch"; do
    [[ $label =~ ^[a-z][a-z0-9]{0,39}$ && $label != yarrow ]] || exit 1
  done
  [[ $mesh != "$images" && $mesh != "$batch" && $images != "$batch" ]] || exit 1
  for f in ../carriage/cache/o.npz ../pymomentum/bounded/bounded.npz \
           cache/yarrow/{front,turn,profile,pose}.png cache/back-yarrow/rear.png \
           ../head-shape/cache/art.png ../neck-form/cache/profile-guide.png cache/posterior-guide.png; do
    [[ -f $f && -s $f ]] || { echo "Missing input: $f" >&2; exit 1; }
  done
  for f in "$mesh" "$images" cache/"$mesh"{,.npz,-audit.json,-head.json} \
           cache/"$images"{,.png,-strands.npz,-verified.json} cache/back-"$images" \
           cache/"$batch"{,.key}; do
    [[ ! -e $f && ! -L $f ]] || { echo "Path in use: $f" >&2; exit 1; }
  done
  export FACET_MESH="$PWD/cache/$mesh.npz" FACET_IMAGES="$PWD/cache/$images"
  sh py study_fit.py "$mesh" "$images" make
  sh py audit.py "$mesh"
  sh py study_fit.py "$mesh" "$images" render
  sh py panel5.py "$batch" yarrow "$images"
  sh py clearance_exact.py "$mesh" "$images"
  sh py study_fit.py "$mesh" "$images" verify
  sh py -c 'import study_fit, unittest; unittest.main(module=None, argv=["check",
      "test_bindings", "test_crest_fit", "test_swoop", "test_turnback", "test_fringe",
      "test_arc_groups", "test_resolve", "test_orbit_color", "test_temple", "test_front_rhythm"])'
)
```

Keep `cache/<mesh>.npz`, `<mesh>-{audit,head}.json`, `<mesh>/` buffers, `<images>-strands.npz`, `<images>/`, `back-<images>/` and `<images>-verified.json` together under `cache/`. For a groom-only trial with identical mesh, cameras and shading, reuse the audited mesh and bare buffers. Generate fresh hair and rear views under a new image label. Any geometry change requires the full sequence.

### Check the evidence before review

1. **Geometry.** Carriage supplies the starting poses. `sculpt.rest()` supplies the independent guarded rest lengths. Require all 55,311 unique edge ratios in `[0.5, 1.5]` in each pose. Check both meshes for zero crossings, degenerate faces or flips and minimum normal cosine above 0.25 against Carriage. An orbital edit passed section checks with 16 inverted faces. Require matching regenerated body contact, no penetration and a finite gap of 0 to 2 mm.
2. **Clearance.** Replay checks every retained centerline against the held mesh. `clearance_exact.py` compares the accelerated checker with an independent segment/triangle test including inward root departures. Inspect the printed counts even on exit 0: require zero hits, disagreements and negative radius samples. Each sample subtracts the rendered tapered radius from point-to-triangle distance. Gaps between samples remain untested.
3. **Replay.** Match both report hashes to the mesh, regenerate mesh and strand arrays exactly, then compare RGB, depth, bare and finished views. Check dimensions and `(yaw, span, cy)` before judging images: front/turn/profile use `(0°/32°/90°, 300, 1576)`, pose `(0°, 701, 1389)`, rear/oblique `(180°/140°, 300, 1576)`. Against Carriage’s `final/pose.png`, require identical RGB across the union `y >= 620 OR x < 360 OR x >= 770`.
4. **Bindings.** Require all 22 fitted tests to pass without skips. Stale `FACET_MESH` or `FACET_IMAGES` can mix bare buffers and finished views. Import `study_fit` first to bind the fitted shader. Reimporting `camera_set` can reset it; rear and replay must share `camera_set.frames`. Use `human_face.strand_mesh` explicitly because a local `strand_mesh.py` shadows the checker.
5. **Visual diagnosis.** Compare neutral and held clay without clothing, pigment or relief. Inspect the jaw corner, lobe attachment and hollow behind the ear. Compare bare skin and then the finished hair at the same camera. A ridge visible only with hair calls for a check of density, tip direction and highlights before changing bone structure.
6. **Blind review.** Give reviewers only the anonymous batch: native front, turn, profile, rear and pose PNGs plus a sheet per code. Inspect the RGB exports for EXIF or text that could reveal a source. Withhold `cache/<batch>.key`, paths and logs. The original painting anchors the front; profile and rear guides are inferred. Record judgments by view and overall before decoding. A camera mismatch or identity leak invalidates the comparison. Use a new batch after decoding.

## Recover a checkpoint

Match the source revision to the private `cache/study-{yarrow,zephyr,briar,cypress}` snapshots, mesh, image label, reports and review record. A commit alone cannot recover the private inputs, renderer state or full run. If a check fails, preserve the first failure, correct its cause and rebuild from Carriage under fresh labels.

| Checkpoint | Recovery and comparison |
|---|---|
| Carriage `58ca932` | Original `o.npz`; use `human_face.groom.style(mesh_path)` for its hair. |
| Sienna `4f2dbb6` | Use that revision’s `human_face.swept_hair` and fit controls. Current defaults differ. |
| Vale `d5bfd5a` | Zero-slope section ends; lost front, turn and profile to Sienna. |
| Review tooling `6513313` | Anonymous five-view batches with native files and sheets. |
| Willow | Lost skin detail and the viewer-left lock: 0 dark pixels where `test_fringe` requires `>70`. |
| Xylem | Replay passed; `test_turnback` found 27 low tips where the limit is strictly `<20`. |
| Yarrow `3bcd1fb` | Mesh `y`, 95,219 retained, 85 portable + 21 fitted tests. Beat Sienna in front, turn and rear, slightly in pose; profile tied. |
| Zephyr | Private groom on `y`, 95,114 retained. Tied Yarrow overall, won front, lost profile because of Zephyr’s ear spike. After the initial timeout, the replacement review had limited sheets and requested native front/profile views. |
| Briar | Private mesh `aa`, 95,581 retained, 96 + 22 passed. Won front; Yarrow won turn, profile and overall. Rear and pose tied. `6449b43` covers the groom only. |
| Cypress `3618361` | Mesh `ab`, output `cypress`, private batch `tidal`. Keep its key private. |

## Cypress measurements and verdicts

Cypress passed **101 portable and 22 fitted tests**, both audits and exact replay of the four primary views plus rear and oblique. Protected lower/left/right RGB changes: **0/0/0**. Body contact gap: **0.003093 mm**.

Private `cache/cypress-provenance.log` records 97,688 generated, 1,976 rejected and **95,712 retained**. Replay found zero crossing centerlines. Comparing the stored float32 roots with barycentric reconstruction gave a maximum difference of 0.00006113 mm. Fast and independent slow checks agreed on 40 strands, ten each from ear edge, nape, forelock and remainder. Across 1,160 post-attachment samples, minimum clearance was **0.003358 mm at the ear**, down from Briar’s 0.106472 mm at the nape. That tiny margin gives no continuous clearance guarantee.

| Measurement | Yarrow | Zephyr | Briar | Cypress |
|---|---:|---:|---:|---:|
| Center crest survivors | 103 | 35 | 96 | 115 |
| Profile hair gap proxy (px) | 0 | 4 | 3 | 4 |
| Ear band, either pose (mm) | 87.55 | same mesh as Yarrow | 87.38 | 84.80 |
| Full section at y=1520, neutral (mm) | 62.43 | same | 62.03 | 60.79 |
| Full section at y=1520, held (mm) | 62.24 | same | 61.94 | 60.90 |

- Count center roots in scalp chart `6 < x < 14, 78 < back < 90`. Briar’s median rise over samples `10:24` was 16.91 mm. Its median terminal Δz was +5.44 mm, so lift alone does not establish backward sweep. Bounding the rear ear arc raised median tip y from 1616.17 to 1632.72 mm between Zephyr and Briar for roots with `abs(x)>61, 1647<y<1655, 3<z<8`. `portrait_review.measure_profile_gap` compares bare and finished profiles above row 319 across columns 244 to 274. This median counts clear pixels until two consecutive darkened pixels. Shadows or an overhanging spike can give a misleadingly small gap.
- Widths are `max(abs(x))` in the ear band `1580 < y < 1635, -2 < z < 40` or across interpolated section edges with `abs(x) < 100`. Cypress reduced the bulge; some remains. Shoulders contaminate lower sections. Report a separate cervical depth band there. The neck measurement in `test_neck_insertion.artwork_widths` covers rows 245 to 255 only; outside that range `np.interp` clamps to the endpoint and supplies no new measurement.

The full blind review timed out. Two narrower reviews followed. The reviewer with sheets and native front/turn views narrowly favored Cypress in front, turn, rear and overall, tied profile and pose, and preferred Yarrow’s hair movement. The native profile/rear/pose reviewer gave Cypress slight edges in profile and rear, Yarrow a slight edge in pose, and called it nearly even overall.

Both recognized the Commander. Remaining concerns are the heavy angular chin, stern expression, simplified ear and lobe, bulky posterior, nape streaks and missing raised, irregular sweep. These static checks establish neither animation nor export readiness. The stills are shared for review; a blind preference gives no release approval.

## Design references

For ear relief, projection and landmark placement, see [Siegert and Magritz, PMC3199840](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199840/), [PMC5550315](https://pmc.ncbi.nlm.nih.gov/articles/PMC5550315/) and [PMC10718655](https://pmc.ncbi.nlm.nih.gov/articles/PMC10718655/). [Wang et al.](https://i.cs.hku.hk/~yzyu/publication/ebhgs-sig09.pdf) inform strand grouping; [Marschner et al.](https://www.cs.cornell.edu/~srm/publications/SG03-hair.pdf) describe fiber scattering. The portrait uses a local lighting approximation. Hidden shape and fit dimensions remain character-specific estimates.
