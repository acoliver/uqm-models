"""Build an offline, iris-aligned comparison of two single-face frontal PNGs."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .landmark_grid import compare, project


def measures(points):
    """Projected spans in reference pixels along/perpendicular to the eye axis."""
    p = np.asarray(points, dtype=float)
    axis = p[473] - p[468]
    spacing = np.linalg.norm(axis)
    if not np.isfinite(spacing) or spacing == 0:
        raise ValueError('Missing eye spacing')
    axis = axis / spacing
    x = p @ axis
    y = p @ [-axis[1], axis[0]]
    return {
        'Mean lid opening': (y[145] - y[159] + y[374] - y[386]) / 2,
        'Mean eye width': (x[133] - x[33] + x[263] - x[362]) / 2,
        'Inner brow above eyes': y[468] - (y[107] + y[336]) / 2,
        'Mouth corner lift': y[13] - (y[61] + y[291]) / 2,
        'Mouth width': x[291] - x[61],
        'Eye line to nose base': y[2] - y[468],
        'Eye line to chin': y[152] - y[468],
        'Jaw span (172 to 397)': x[397] - x[172],
        'Chin span (148 to 377)': x[377] - x[148],
    }


LEFT_JAW = (172, 136, 150, 149, 176, 148, 152)
RIGHT_JAW = (397, 365, 379, 378, 400, 377, 152)


def jaw_width(points, row):
    """Intersect both aligned lower oval polylines at one reference y."""
    def section(indices):
        x, y = np.asarray(points)[list(indices)].T
        if not np.all(np.diff(y) > 0) or not y[0] <= row <= y[-1]:
            raise ValueError('Ambiguous or missing jaw section')
        return np.interp(row, y, x)

    return section(RIGHT_JAW) - section(LEFT_JAW)


def patch_delta(image, samples, controls, radius):
    """Mean Lab (sRGB, D65) in square patches minus nearby controls."""
    import cv2

    def average(centers):
        if not centers or not isinstance(radius, int) or radius < 0:
            raise ValueError('Invalid patch definition')
        values = []
        for x, y in centers:
            if not (radius <= x < image.width-radius and radius <= y < image.height-radius):
                raise ValueError('Patch outside image')
            patch = image.crop((x-radius, y-radius, x+radius+1, y+radius+1))
            rgb = np.asarray(patch.convert('RGB'), dtype=np.float32) / 255
            values.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).mean(axis=(0, 1)))
        return np.mean(values, axis=0, dtype=float)

    return average(samples) - average(controls)


def sections(images, points, spec):
    rows = []
    for y in spec['levels']:
        widths = [jaw_width(p, y) for p in points]
        rows.append(dict(label=f'Oval width at y={y} (px)', a=widths[0], b=widths[1]))
    for label, samples, controls in spec['patches']:
        values = [patch_delta(im, samples, controls, spec['radius']) for im in images]
        for axis, pair in zip(('L*', 'a*'), np.array(values).T):
            rows.append(dict(label=f'{label} ({axis})', a=pair[0], b=pair[1]))
    return rows


def manual_pairs(annotations, matrix):
    items = []
    for label, pair in annotations.items():
        pair = np.asarray(pair, dtype=float)
        if pair.shape != (2, 2) or not np.isfinite(pair).all():
            raise ValueError(f'Expected two finite xy pairs for {label}')
        items.append(dict(label=label, a=pair[0].tolist(), b=project(pair[1:], matrix)[0].tolist()))
    return items


def page(data):
    template = Path(__file__).with_name('landmark_view.html').read_text(encoding='utf-8')
    if template.count('__LANDMARK_DATA__') != 1:
        raise ValueError('Template must have one data slot')
    text = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return template.replace('__LANDMARK_DATA__', text)


def registered(image, matrix, size, zoom=3):
    # Pillow takes the inverse map, in pixel-boundary coordinates.
    inverse = np.linalg.inv(matrix) @ np.diag([1 / zoom, 1 / zoom, 1])
    return image.convert('RGB').transform(tuple(v * zoom for v in size), Image.Transform.AFFINE,
                                          inverse[:2].ravel(), Image.Resampling.BICUBIC,
                                          fillcolor=(13, 16, 21))


def embedded(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def report(reference, candidate, detector, name, annotations, sampling=None):
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as links
    from .fit_commander import detect_landmarks

    a, raw = [detect_landmarks(path, detector) for path in (reference, candidate)]
    if a.shape != (478, 2) or raw.shape != a.shape:
        raise ValueError('Expected 478 points including both iris centers')
    fit = compare(a, raw)
    b = fit['aligned']
    left, right = measures(a), measures(b)
    features = [links.FACE_LANDMARKS_CONTOURS, links.FACE_LANDMARKS_NOSE,
                links.FACE_LANDMARKS_LEFT_IRIS, links.FACE_LANDMARKS_RIGHT_IRIS]

    def edges(groups):
        return sorted({tuple(sorted((e.start, e.end))) for group in groups for e in group})

    with Image.open(reference) as ref, Image.open(candidate) as model:
        details = {}
        if sampling:
            images = [registered(im, transform, ref.size, zoom=1)
                      for im, transform in ((ref, np.eye(3)), (model, fit['matrix']))]
            details = dict(sections=sections(images, (a, b), sampling), sampling=sampling)
        return dict(**details, width=ref.width, height=ref.height, referenceName='Drawing', candidateName=name,
                    reference=embedded(registered(ref, np.eye(3), ref.size)),
                    candidate=embedded(registered(model, fit['matrix'], ref.size)),
                    a=a.tolist(), b=b.tolist(), matrix=fit['matrix'].tolist(),
                    edges=edges([links.FACE_LANDMARKS_TESSELATION]), features=edges(features),
                    manual=manual_pairs(annotations, fit['matrix']),
                    metrics=[dict(label=k, a=v, b=right[k]) for k, v in left.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference', 'candidate', 'detector', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--name', default='Model')
    parser.add_argument('--annotations', type=Path, help='JSON mapping labels to [drawing xy, model xy]')
    parser.add_argument('--sampling', type=Path, help='Optional registered reference patches and jaw rows')
    args = parser.parse_args()
    marks = json.loads(args.annotations.read_text()) if args.annotations else {}
    data = report(args.reference, args.candidate, args.detector, args.name, marks,
                  json.loads(args.sampling.read_text()) if args.sampling else None)
    html = page(data)
    with args.output.open('x', encoding='utf-8') as f:
        f.write(html)
    for m in data['metrics']:
        print(f"{m['label']}: {m['a']:.2f} -> {m['b']:.2f}")


if __name__ == '__main__':
    main()
