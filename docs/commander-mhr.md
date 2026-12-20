# Commander native MHR comparison

This first-party runner preserves a reproducible CPU-only comparison of the native pure-PyTorch MHR loader. It consumes an existing source checkout and converted model assets supplied by the caller, checks their SHA-256 pins, and writes the neutral/bent, correctives-on/off results. It never downloads, installs, or bundles MHR source or assets.

## Run

Use the Python environment that already provides PyTorch and NumPy. The repository and model assets are explicit external resources:

```sh
python -B -m tools.human_mhr.compare \
  --mhr-repo /path/to/existing/MHR \
  --assets /path/to/existing/converted/assets \
  --output /path/to/comparison-output
```

The checked-in recipe defaults to `recipes/people/commander-mhr.json`; pass `--recipe /path/to/recipe.json` to use another local pin set. `--mhr-repo` must contain `mhr/__init__.py`; `--assets` must contain each pinned file. Validation happens before importing upstream modules. There is no network fallback. Use `python -B -m unittest tests.test_human_mhr -v` for focused tests.

The runner loads LOD 1 on CPU with two Torch threads. It evaluates a zero identity vector and zero face expression vector at neutral and with only `l_elbow_bend=1.2` radians. Each pose is evaluated with native `apply_correctives=True` and `False`. Output is four compressed NPZ files plus `summary.json`; the report keeps base identity parameter count/state separate from posed geometry and same-pose corrective displacement. Timings are machine-dependent measurements.

## Evidence and target limits

`recipes/people/commander-mhr.json` pins the upstream source revision, asset release, converted asset digests, LOD, right-handed axes and test pose. Its observed reference features are image-space landmarks/chords read from the Commander references. They are not 3D measurements. The inferred centers/contact hints are explicitly weaker and separate; the failed previous generated clay diagnostic is recorded as a separate comparison note. The shirtless and clothed images are referenced by project-relative paths, not copied here. If unavailable in a checkout, locate them externally and do not substitute generated diagnostics.

The default zero identity demonstrates loading and reproducibility; it does not claim a likeness fit. Reference pixel chords do not prove anatomy, joint locations, depth, contact, or occlusion in 3D. This tool reports mesh and pose behavior only, not visual acceptance or fitted-identity quality.
