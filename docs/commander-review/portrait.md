# Commander portrait checkpoint: Carriage

The current speaking result is [Tern in the station uniform](station.md), a separate fixed-camera 2.5D shot with folded arms. This page records the static Carriage portrait reviewed on 27 December 2026. Each lossless WebP preserves the RGB pixels of the delivered PNG. The [original painting](../../characters/races/commander/hero_shirtless.png) supplies the front view (crop `423,0,686,305`). The study used an AI interpretation for the side. Its cheek depth, ear anatomy and neck length are hypotheses.

| Front | Three-quarter |
| --- | --- |
| [![Front portrait](images/carriage-front.webp)](images/carriage-front.webp) | [![Three-quarter portrait](images/carriage-turn.webp)](images/carriage-turn.webp) |
| Profile | Crossed arms |
| [![Right-facing profile](images/carriage-profile.webp)](images/carriage-profile.webp) | [![Crossed arms and shirt](images/carriage-pose.webp)](images/carriage-pose.webp) |

The turn shows a clearer rear jaw angle and a distinct neck. The review also identified problems: the cheek looks flat from the side and swollen below the eye, the ear lacks inner folds, the nape turns abruptly, and the hairline and highlights have lost variation. These are findings for this dated static checkpoint. The game GLB and the [historical motion trials](README.md#historical-fold-motion-and-mouth-experiments) use different geometry.

## What a clone contains

`tools/human_face/section_fit.py` fits a registered head and neck in millimetres (+Y up, +Z forward). The Commander profile specifies elevation, rear displacement, lateral narrowing and forward carriage. It uses a shared jaw corner and a muscle path from mastoid to sternum. The optimizer limits strain on edges incident to the active region. Whole-mesh orientation, crossings and body contact need separate tests.

`scalp.py` samples roots by triangle area. `groom.py` integrates regional directions across a scalp chart with a fixed seed. `fiber_light.py` computes colors and radii from view-space strands. The scalp frame and presets assume the Commander registration. `head_form.py` and `portrait_material.py` are separate landmark-relative experiments. The latter selects connected eye surfaces; the delivered portrait used a registered painting on a continuous mesh.

Run the portable fixture tests from the repository root with NumPy, SciPy and Numba available. They need no production mesh or network access:

```sh
PYTHONPATH=tools python3 -B -m unittest tests.test_head_form tests.test_portrait_material tests.test_section_fit tests.test_portrait_groom
```

## Check the delivered arrays with local study inputs

The external rig, generated meshes, render buffers and scratch renderer stay outside Git. A clean clone can run the fixture tests and display the checkpoint. The following additional check requires the retained `scratch/human-lab/pose-system/repair/model-study` workspace, its Python environment and the original guarded rest from `sculpt.rest()`. The script runs from `carriage` with the study wrapper, which includes the tracked `tools` directory on `PYTHONPATH`. Use the original topology and vertex order.

```sh
cd scratch/human-lab/pose-system/repair/model-study/carriage
export TMPDIR="$PWD/cache"
sh py - <<'PY'
from pathlib import Path
import hashlib
import numpy as np
from human_face import groom, section_fit
from sculpt import rest

source = Path('../neck-form/cache/d.npz')
assert hashlib.sha256(source.read_bytes()).hexdigest() == '975aaaf359c470b72bb580f192f8c69730279904ab0b1e587a07319f86f6f410'
model = dict(np.load(source))
faces, previous, guarded = model['faces'], model['neutral_mm'], rest()
tags = np.load('../pymomentum/bounded/bounded.npz')['face_tags']
allowed = np.ones(len(previous), bool)
allowed[faces[tags != 'T']] = False
poses = ('neutral_mm', 'trial_mm')
for key in poses:
    x, y, _ = model[key].T
    allowed &= (abs(x) < 110) & (y > 1405) & ((abs(x) < 69) | (y > 1510))
for key in poses:
    model[key] = section_fit.fit(model[key], previous, model['neutral_mm'], faces, guarded, allowed)
mesh = Path('cache/o.npz')
for actual, archive in [(model, mesh), (groom.style(mesh), 'cache/final-strands.npz')]:
    with np.load(archive) as expected:
        assert actual.keys() == set(expected.files)
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name], strict=True)
PY
sha256sum -c cache/final-evidence.sha256
```

The study replay checked both poses, all ten mesh arrays, all eight groom arrays (95,447 strands of 30 samples), four supersampled RGB and depth buffers, bare renders and finished pixels. The smallest sampled forearm contact gap was 0.003093 mm. Compared with the preceding study, the crossed-arm view retained every pixel below row 619 and outside columns 360 through 769. These static checks do not cover speech, deformation, moving hair or export.

| Local file | SHA-256 |
| --- | --- |
| `cache/o.npz` | `37486f58b3213b73653b9fe9cc6523a70fba8e089d0603f9b179a3562ae10224` |
| `cache/final-strands.npz` | `888f96b10764e99b72973bf6f61f3eb2815882f36d8b8ba155feb920e7330a14` |
| `cache/release.json` | `c1ddd278a583ff4a0f89192e1cb68d7f97b8e3bd13299a2a28df098725e48cdb` |

Design references: [mandible](https://www.ncbi.nlm.nih.gov/books/NBK532292/), [neck muscles](https://www.ncbi.nlm.nih.gov/books/NBK542313/), [hair grouping](https://i.cs.hku.hk/~yzyu/publication/ebhgs-sig09.pdf), [field integration](https://www.museth.org/Ken/Publications_files/Ghoniem-Museth_SIG13.pdf) and [fiber scattering](https://www.cs.cornell.edu/~srm/publications/SG03-hair.pdf). The section targets and lighting approximations are specific to this interpretation.
