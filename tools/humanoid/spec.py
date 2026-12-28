"""Validation and prior completion for ``humanoid-spec.v1`` character specs.

A spec carries named measurements as ``{value, low, high, source}`` objects.
Missing segments with a Drillis and Contini stature fraction are filled as
``prior`` measurements; segments without a fraction stay missing and are
reported. No body model is imported or assumed.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path


SCHEMA = "humanoid-spec.v1"

SEGMENT_FIELDS = (
    "upper_arm", "forearm", "hand", "thigh", "shank", "foot",
    "shoulder_breadth", "hip_breadth", "torso", "neck", "head_height",
    "shoulder_height",  # shoulder joint centre above the floor, standing
    "shoulder_spacing",  # between the shoulder joint centres; shoulder_breadth is between the acromia
)
GIRTH_FIELDS = (
    "neck", "chest", "waist", "hips", "biceps", "forearm",
    "wrist", "thigh", "calf", "ankle",
    # A figure with breasts gives these two in place of the chest: at the fullest point and just below the breast.
    "bust", "underbust",
)
# Optional silhouette targets for muscles that no tape girth can size: torso width just below the armpits,
# torso depth at the chest, and shoulder joint to the outer edge of the deltoid.
BREADTH_FIELDS = ("back_width", "chest_depth", "deltoid_reach")
# Optional side-view targets: how far the front of the trunk lies ahead of its front at hip height.
# Negative values lie behind it.
TRUNK_FRONT_FIELDS = ("lower_belly", "belly", "waist", "ribs", "chest")
# Optional front-view targets: the width of the trunk without the arms.
TRUNK_WIDTH_FIELDS = ("lower_belly", "belly", "waist", "ribs")
# Optional side-view targets: the front to back distance of the trunk near the midline.
TRUNK_DEPTH_FIELDS = ("waist", "chest")
# Explicit per-muscle sizes for muscles no girth or breadth target measures.
MUSCLE_SIZE_FIELDS = ("rectus_abdominis", "external_oblique", "erector_spinae")
# Optional fitted head shapes of the body model, which set the face. The limit matches the identity fit.
HEAD_SHAPE_COUNT = 20
HEAD_SHAPE_LIMIT = 3.0
SOURCES = ("observed", "inferred", "prior")
TOP_FIELDS = {"schema", "name", "stature_cm", "sex", "segments_cm",
              "girths_cm", "breadths_cm", "trunk_front_cm", "trunk_width_cm", "trunk_depth_cm", "muscle_sizes_cm",
              "head_shapes", "references",
              "stylized", "stylized_reason"}
MEASUREMENT_KEYS = {"value", "low", "high", "source"}
REFERENCE_KEYS = {"image", "view", "role"}

# Drillis and Contini segment lengths as fractions of stature. Only these
# segments have a prior fraction; other segments stay missing when absent.
STATURE_FRACTIONS = {
    "upper_arm": 0.162,  # joint centres; ANSUR II with de Leva endpoint shifts
    "forearm": 0.161,
    "hand": 0.108,
    "thigh": 0.245,
    "shank": 0.246,
}

# Screening ranges. The shank/thigh range is still provisional. Kept in one
# table so the bounds can be revised in a single place.
RATIO_RANGES = {
    "forearm/upper_arm": (0.87, 1.11),  # joint centres; P01 women to P99 men, docs/humanoid-research.md
    "shank/thigh": (0.80, 1.15),
}


def load_spec(path):
    """Load a spec JSON file and return ``(spec, report)``.

    ``spec`` is the validated, prior-completed spec when the report is valid;
    ``report`` always carries ``valid``, ``errors``, ``warnings``,
    ``accepted_warnings``, ``missing`` and ``filled``.
    """
    with open(path, "r", encoding="utf-8") as handle:
        report = validate_spec(json.load(handle))
    return report["spec"], report


def validate_spec(data):
    """Validate a spec dict, filling missing segments from stature priors.

    Returns a report dict; never mutates ``data``. Errors make ``valid``
    false. Warnings are ratio checks against ``RATIO_RANGES``; when the spec
    is ``stylized`` with a reason, warnings are retained but listed as
    accepted.
    """
    errors, warnings = [], []
    if not isinstance(data, dict):
        return _report(False, ["spec must be a JSON object"], [], [], [], {},
                       data if isinstance(data, dict) else {})

    for key in sorted(set(data) - TOP_FIELDS):
        errors.append(f"unknown field: {key}")
    for key in ("schema", "name", "stature_cm", "sex", "segments_cm",
                "girths_cm", "references"):
        if key not in data:
            errors.append(f"missing field: {key}")

    if data.get("schema") not in (None, SCHEMA):
        errors.append(f"schema must be {SCHEMA!r}")
    if "name" in data and (not isinstance(data["name"], str) or not data["name"]):
        errors.append("name must be a non-empty string")
    if "sex" in data and (not isinstance(data["sex"], str) or not data["sex"]):
        errors.append("sex must be a non-empty string")

    if "stature_cm" in data:
        _validate_measurement(data["stature_cm"], "stature_cm", errors)

    segments = data.get("segments_cm")
    if segments is not None:
        if not isinstance(segments, dict):
            errors.append("segments_cm must be an object")
        else:
            for name, value in segments.items():
                if name not in SEGMENT_FIELDS:
                    errors.append(f"unknown segment: {name}")
                else:
                    _validate_measurement(value, f"segments_cm.{name}", errors)

    girths = data.get("girths_cm")
    if girths is not None:
        if not isinstance(girths, dict):
            errors.append("girths_cm must be an object")
        else:
            for name, value in girths.items():
                if name not in GIRTH_FIELDS:
                    errors.append(f"unknown girth: {name}")
                else:
                    _validate_measurement(value, f"girths_cm.{name}", errors)
            _validate_bust(girths, errors)

    if "breadths_cm" in data:
        breadths = data["breadths_cm"]
        if not isinstance(breadths, dict):
            errors.append("breadths_cm must be an object")
        else:
            for name, value in breadths.items():
                if name not in BREADTH_FIELDS:
                    errors.append(f"unknown breadth: {name}")
                else:
                    _validate_measurement(value, f"breadths_cm.{name}", errors)

    if "trunk_front_cm" in data:
        trunk_front = data["trunk_front_cm"]
        if not isinstance(trunk_front, dict):
            errors.append("trunk_front_cm must be an object")
        else:
            for name, value in trunk_front.items():
                if name not in TRUNK_FRONT_FIELDS:
                    errors.append(f"unknown trunk front: {name}")
                else:
                    _validate_measurement(value, f"trunk_front_cm.{name}", errors, signed=True)

    for section, noun, fields in (("trunk_width_cm", "trunk width", TRUNK_WIDTH_FIELDS),
                                  ("trunk_depth_cm", "trunk depth", TRUNK_DEPTH_FIELDS)):
        if section not in data:
            continue
        rows = data[section]
        if not isinstance(rows, dict):
            errors.append(f"{section} must be an object")
            continue
        for name, value in rows.items():
            if name not in fields:
                errors.append(f"unknown {noun}: {name}")
            else:
                _validate_measurement(value, f"{section}.{name}", errors)

    if "muscle_sizes_cm" in data:
        muscle_sizes = data["muscle_sizes_cm"]
        if not isinstance(muscle_sizes, dict):
            errors.append("muscle_sizes_cm must be an object")
        else:
            for name, value in muscle_sizes.items():
                if name not in MUSCLE_SIZE_FIELDS:
                    errors.append(f"unknown muscle size: {name}")
                else:
                    _validate_measurement(value, f"muscle_sizes_cm.{name}", errors)

    if "head_shapes" in data:
        _validate_head_shapes(data["head_shapes"], errors)

    references = data.get("references")
    if references is not None:
        if not isinstance(references, list):
            errors.append("references must be a list")
        else:
            for index, reference in enumerate(references):
                _validate_reference(reference, f"references[{index}]", errors)

    stylized = data.get("stylized", False)
    if stylized is not True and stylized is not False:
        errors.append("stylized must be a boolean")
    if stylized is True and not (isinstance(data.get("stylized_reason"), str)
                                 and data["stylized_reason"]):
        errors.append("stylized requires a non-empty stylized_reason")
    if "stylized_reason" in data and stylized is not True:
        errors.append("stylized_reason requires stylized: true")

    if errors:
        return _report(False, errors, [], [], _missing_segments(segments), {}, data)

    completed = copy.deepcopy(data)
    filled = {}
    stature = float(data["stature_cm"]["value"])
    for name, fraction in STATURE_FRACTIONS.items():
        if name not in completed["segments_cm"]:
            value = stature * fraction
            completed["segments_cm"][name] = {
                "value": value, "low": value * 0.9, "high": value * 1.1,
                "source": "prior",
            }
            filled[name] = completed["segments_cm"][name]

    warnings = _ratio_warnings(completed["segments_cm"])
    accepted = warnings if stylized is True else []
    return _report(True, [], warnings, accepted,
                   _missing_segments(completed["segments_cm"]), filled, completed)


def _report(valid, errors, warnings, accepted_warnings, missing, filled, spec):
    return {
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "accepted_warnings": accepted_warnings,
        "missing": missing,
        "filled": filled,
        "spec": spec,
    }


def _missing_segments(segments):
    if not isinstance(segments, dict):
        return list(SEGMENT_FIELDS)
    return [name for name in SEGMENT_FIELDS if name not in segments]


def _ratio_warnings(segments):
    warnings = []
    for pair, (low, high) in RATIO_RANGES.items():
        numerator, denominator = pair.split("/")
        if numerator in segments and denominator in segments:
            ratio = float(segments[numerator]["value"]) / float(segments[denominator]["value"])
            if not low <= ratio <= high:
                warnings.append(
                    f"{pair} ratio {ratio:.3f} outside range [{low}, {high}]"
                )
    return warnings


def _validate_measurement(value, path, errors, signed=False):
    if not isinstance(value, dict):
        errors.append(f"{path} must be an object with value, low, high, source")
        return
    for key in sorted(set(value) - MEASUREMENT_KEYS):
        errors.append(f"unknown field: {path}.{key}")
    for key in ("value", "low", "high", "source"):
        if key not in value:
            errors.append(f"missing field: {path}.{key}")
    numbers = {}
    for key in ("value", "low", "high"):
        if key in value:
            number = value[key]
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                errors.append(f"{path}.{key} must be a number")
            elif not math.isfinite(number) or (number <= 0 and not signed):
                errors.append(f"{path}.{key} must be finite" + ("" if signed else " and positive"))
            else:
                numbers[key] = float(number)
    if "value" in numbers and "low" in numbers and numbers["low"] > numbers["value"]:
        errors.append(f"{path}.low ({numbers['low']}) exceeds value ({numbers['value']})")
    if "value" in numbers and "high" in numbers and numbers["value"] > numbers["high"]:
        errors.append(f"{path}.value ({numbers['value']}) exceeds high ({numbers['high']})")
    if "source" in value and value["source"] not in SOURCES:
        errors.append(f"{path}.source must be one of {list(SOURCES)}")


def _validate_bust(girths, errors):
    if "chest" in girths and "bust" in girths:
        errors.append("girths_cm takes chest or bust, not both")
    if ("bust" in girths) != ("underbust" in girths):
        errors.append("girths_cm.bust and girths_cm.underbust must be given together")
        return
    bust, underbust = (row.get("value") if isinstance(row, dict) else None
                       for row in (girths.get("bust"), girths.get("underbust")))
    if all(isinstance(value, (int, float)) for value in (bust, underbust)) and bust <= underbust:
        errors.append("girths_cm.bust must exceed girths_cm.underbust")


def _validate_head_shapes(section, errors):
    if not isinstance(section, dict) or set(section) != {"values", "source"}:
        errors.append("head_shapes must be an object with values and source")
        return
    values = section["values"]
    if not isinstance(values, list) or len(values) != HEAD_SHAPE_COUNT:
        errors.append(f"head_shapes.values must be a list of {HEAD_SHAPE_COUNT} numbers")
    elif any(isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) <= HEAD_SHAPE_LIMIT
             for v in values):
        errors.append(f"head_shapes.values must be numbers within {HEAD_SHAPE_LIMIT} of zero")
    if section["source"] not in SOURCES:
        errors.append(f"head_shapes.source must be one of {list(SOURCES)}")


def _validate_reference(reference, path, errors):
    if not isinstance(reference, dict):
        errors.append(f"{path} must be an object with image, view, role")
        return
    for key in sorted(set(reference) - REFERENCE_KEYS):
        errors.append(f"unknown field: {path}.{key}")
    for key in ("image", "view", "role"):
        if key not in reference:
            errors.append(f"missing field: {path}.{key}")
    image = reference.get("image")
    if image is not None:
        if not isinstance(image, str) or not image:
            errors.append(f"{path}.image must be a non-empty path string")
        elif Path(image).is_absolute():
            errors.append(f"{path}.image must be a relative path")
    for key in ("view", "role"):
        if key in reference and (not isinstance(reference[key], str) or not reference[key]):
            errors.append(f"{path}.{key} must be a non-empty string")
