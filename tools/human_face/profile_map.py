"""Build a hand-marked, similarity-aligned profile comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .landmark_grid import compare
from .landmark_report import embedded, page, registered


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _validated(spec):
    if not isinstance(spec, dict):
        raise ValueError('Profile marks must be an object')
    sizes = spec.get('sizes')
    if not isinstance(sizes, (list, tuple)) or len(sizes) != 2:
        raise ValueError('sizes must contain reference and candidate dimensions')
    for size in sizes:
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(not _integer(v) or v <= 0 for v in size)):
            raise ValueError('image dimensions must be positive integers')

    points = spec.get('points')
    if not isinstance(points, dict) or not points:
        raise ValueError('points must be a non-empty mapping')
    labels = list(points)
    coordinates = []
    for label, values in points.items():
        if not isinstance(label, str) or not label:
            raise ValueError('point labels must be non-empty strings')
        try:
            value = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f'point {label!r} must contain four finite coordinates') from error
        if value.shape != (4,) or not np.isfinite(value).all():
            raise ValueError(f'point {label!r} must contain four finite coordinates')
        if (value[0] < 0 or value[1] < 0 or value[0] >= sizes[0][0] or value[1] >= sizes[0][1]
                or value[2] < 0 or value[3] < 0 or value[2] >= sizes[1][0] or value[3] >= sizes[1][1]):
            raise ValueError(f'point {label!r} is outside its image')
        coordinates.append(value)
    coordinates = np.asarray(coordinates, dtype=float)

    anchors = spec.get('anchors')
    if (not isinstance(anchors, (list, tuple)) or len(anchors) != 2
            or anchors[0] == anchors[1] or any(label not in points for label in anchors)):
        raise ValueError('anchors must name two distinct known points')
    uncertain = spec.get('uncertain', [])
    if not isinstance(uncertain, (list, tuple)) or any(label not in points for label in uncertain):
        raise ValueError('uncertain must contain known point labels')

    paths = {}
    for key in ('outline', 'structure'):
        groups = spec.get(key, [])
        if not isinstance(groups, (list, tuple)):
            raise ValueError(f'{key} must be a list of point paths')
        validated = []
        for group in groups:
            if not isinstance(group, (list, tuple)) or any(label not in points for label in group):
                raise ValueError(f'{key} paths must contain known point labels')
            validated.append(group)
        paths[key] = validated

    measures = spec.get('measures', [])
    if not isinstance(measures, (list, tuple)):
        raise ValueError('measures must be a list')
    for measure in measures:
        if (not isinstance(measure, (list, tuple)) or len(measure) != 4
                or not isinstance(measure[0], str) or measure[1] not in points
                or measure[2] not in points or measure[3] not in ('x', 'y', 'span')):
            raise ValueError('measure must be [label, known start, known end, x|y|span]')

    views = spec.get('views', {})
    if not isinstance(views, dict):
        raise ValueError('views must be a mapping')
    for label, rect in views.items():
        if (not isinstance(label, str) or not isinstance(rect, (list, tuple)) or len(rect) != 4
                or any(not _integer(v) for v in rect)):
            raise ValueError('views must map names to integer [x, y, width, height] rectangles')
        x, y, width, height = rect
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > sizes[0][0] or y + height > sizes[0][1]:
            raise ValueError(f'view {label!r} is outside the reference image')
    step = spec.get('step', 50)
    if not _integer(step) or step <= 0:
        raise ValueError('step must be a positive integer')
    return sizes, labels, coordinates, anchors, uncertain, paths, measures, views, step


def alignment(spec):
    """Fit the candidate points to the reference using only the two pinned anchors."""
    _, labels, points, anchors, _, _, _, _, _ = _validated(spec)
    anchor_indices = [labels.index(label) for label in anchors]
    return compare(points[:, :2], points[:, 2:], anchors=anchor_indices)


def profile(image_a, image_b, spec, name):
    """Create viewer data from reference/candidate images and hand-marked points."""
    sizes, labels, points, anchors, uncertain, paths, measures, views, step = _validated(spec)
    if image_a.size != tuple(sizes[0]) or image_b.size != tuple(sizes[1]):
        raise ValueError('spec sizes must match the reference and candidate images')
    fit = compare(points[:, :2], points[:, 2:], anchors=[labels.index(label) for label in anchors])
    a, b = points[:, :2], fit['aligned']
    index = {label: i for i, label in enumerate(labels)}

    def path_edges(groups):
        return [(index[start], index[end]) for group in groups
                for start, end in zip(group, group[1:])]

    metric_data = []
    for label, start, end, axis in measures:
        first, second = index[start], index[end]
        delta_a, delta_b = a[second] - a[first], b[second] - b[first]
        if axis == 'span':
            value_a, value_b = np.linalg.norm(delta_a), np.linalg.norm(delta_b)
        else:
            component = 0 if axis == 'x' else 1
            value_a, value_b = delta_a[component], delta_b[component]
        metric_data.append(dict(label=label, a=float(value_a), b=float(value_b)))

    reference = registered(image_a, np.eye(3), image_a.size, zoom=1)
    candidate = registered(image_b, fit['matrix'], image_a.size, zoom=1)
    full_views = {**views, 'full': [0, 0, image_a.width, image_a.height]}
    return dict(
        width=image_a.width, height=image_a.height,
        reference=embedded(reference), candidate=embedded(candidate),
        referenceName='AI-inferred profile', candidateName=name,
        a=a.tolist(), b=b.tolist(),
        edges=path_edges(paths['structure']), features=path_edges(paths['outline']),
        manual=[], metrics=metric_data, matrix=fit['matrix'].tolist(),
        profile=dict(
            labels=labels, uncertain=[index[label] for label in uncertain],
            views=full_views, step=step,
            alignment=(f"Only {anchors[0]!r} and {anchors[1]!r} are fixed. "
                       "Both portraits share one uniform scale and rotation after alignment."),
            guide='The original artwork shows only the front. The side guide is an AI interpretation.',
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('guide', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('marks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--name', default='Model')
    args = parser.parse_args()
    spec = json.loads(args.marks.read_text(encoding='utf-8'))
    with Image.open(args.guide) as guide, Image.open(args.model) as model:
        html = page(profile(guide, model, spec, args.name))
    with args.output.open('x', encoding='utf-8') as output:
        output.write(html)


if __name__ == '__main__':
    main()
