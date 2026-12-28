"""What a spec leaves open: how large the bare trunk is, and how large the muscles that no tape measures are.

Bare trunk. A chest girth cannot tell ribcage from muscle, so stature and sex give the trunk a size of its own.
Source: ANSUR II public data, US Army 2010-2012, 4082 men and 1986 women
(https://www.openlab.psu.edu/datasets/ansur2/; definitions in NATICK/TR-11/017). ANSUR measures skin over muscle
and fat, so the model's trunk without muscles is taken to be the trunk of a lean, lightly muscled person: the
third of each sex whose flexed biceps circumference and waist circumference, each as a residual from a linear fit
on stature, are both in the lowest third (880 men, 457 women). No further muscle is subtracted from them.
In that group ``chestcircumference`` and ``chestdepth`` are fitted by least squares on stature, giving
value = at 175 cm + slope * (stature - 175).

For men the spread is the group's residual standard deviation. For women both measurements include the bust,
which stature does not predict and which the lean group under-represents, so the spread is the residual standard
deviation of all women, about twice as wide. ANSUR chest breadth is not used: it is read at full inspiration with
the tissue pressed to the ribs, which no cut of the model's skin reproduces.

Muscularity. Limb and neck girths show how muscular a body is. The muscles of the trunk and shoulders lean towards
the same size relative to their ``reference_size_cm``, or to their upper bound where the table gives none. These two spreads are judgements, not measurements: they keep the
prior soft enough for explicit targets to override.

Body fat. Fat hides the relief of the muscles under it. Its share of body weight comes from the fitted girths by the
US Navy formulas (Hodgdon and Beckett 1984, reports 84-11 and 84-29; standard error 3.5 points for men and 3.7 for
women). Its thickness comes from Leahy et al. 2012 (Ultrasound Med Biol, 83 men and 52 women aged 18 to 29), whose
equations give the share from ultrasound thickness at two sites. One share cannot give two thicknesses, so all sites
are taken to grow in proportion to their medians. No forearm or chest was measured: the forearm takes the upper arm's
value and the whole trunk the abdomen's, which are judgements.
"""
import math


REFERENCE_STATURE_CM = 175.0
# measurement: (value at the reference stature, slope per cm of stature, standard deviation), all in cm
BARE_TRUNK = {
    "male": {"chest_girth": (95.41, 0.2955, 4.3), "chest_depth": (22.32, 0.0769, 1.5)},
    "female": {"chest_girth": (91.00, 0.3611, 8.0), "chest_depth": (23.56, 0.1138, 2.7)},
}
# The tape station at ANSUR's chest level: the fullest part of the chest, which on women is the bust.
BARE_TRUNK_STATION = {"male": "chest", "female": "bust"}
# Standard deviations of size / upper bound about the body's muscularity.
TRUNK_MUSCLE_SPREAD = 0.2
LIMB_MUSCLE_SPREAD = 0.25


def bare_trunk(sex, stature_cm):
    """Expected bare-trunk measurements as {name: (value_cm, sd_cm)}; empty for a sex the data does not cover."""
    return {name: (at_reference + slope * (stature_cm - REFERENCE_STATURE_CM), sd)
            for name, (at_reference, slope, sd) in BARE_TRUNK.get(sex, {}).items()}


# Median thickness in mm by site, then percent fat = constant + sum(coefficient * thickness in mm).
FAT_SITES_MM = {"male": {"abdomen": 13.9, "triceps": 6.0, "thigh": 6.2, "calf": 4.2},
                "female": {"abdomen": 28.2, "triceps": 14.7, "thigh": 14.3, "calf": 9.8}}
FAT_EQUATION = {"male": (7.65, {"abdomen": 0.36, "thigh": 0.59}), "female": (17.95, {"abdomen": 0.28, "calf": 0.54})}
FAT_SITE = {"torso": "abdomen", "upper_arm": "triceps", "forearm": "triceps", "thigh": "thigh", "calf": "calf"}


def body_fat(sex, stature, neck, navel, waist, hips):
    """Percent body fat from girths and stature in cm, or None where the formula does not apply."""
    girth = {"male": navel - neck, "female": waist + hips - neck}.get(sex, 0.)
    if girth <= 0:
        return None
    if sex == "male":
        density = 1.0324 - 0.19077 * math.log10(girth) + 0.15456 * math.log10(stature)
    else:
        density = 1.29579 - 0.35004 * math.log10(girth) + 0.22100 * math.log10(stature)
    return 495 / density - 450


def fat_thickness(sex, percent):
    """Thickness in cm of the fat under the skin, by region."""
    constant, per_mm = FAT_EQUATION[sex]
    sites = FAT_SITES_MM[sex]
    of_median = max(percent - constant, 0.) / sum(coefficient * sites[site] for site, coefficient in per_mm.items())
    return {region: of_median * sites[site] / 10 for region, site in FAT_SITE.items()}
