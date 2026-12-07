"""hscam_pose.state — the loaded data every module and the notebook share.

Four containers.  They are created empty and FILLED IN PLACE, never replaced, so a
name imported from here (in a module or in the notebook) always refers to the same
object:

    TILEXY         tile name -> (x, y) in zaber units          load_tiles()
    BUNDLES        cohort -> pipeline bundle                   register_bundles()
    SESS           [(cohort, session, animal), ...]            register_bundles()
    REL_BY_ANIMAL  animal -> set of release-tile names         register_bundles()
"""
from arena import config

TILEXY        = {}
BUNDLES       = {}
SESS          = []
REL_BY_ANIMAL = {}


def load_tiles():
    """Fill TILEXY from the arena loaded by paths.setup()."""
    TILEXY.clear()
    TILEXY.update({r['name']: (float(r['ls']), float(r['ax3']))
                   for _, r in config.zaber_ccf.iterrows()})
    return TILEXY


def register_bundles(bundle_by_cohort):
    """Fill BUNDLES / SESS / REL_BY_ANIMAL from {cohort: bundle}  (the notebook's §0.10)."""
    BUNDLES.clear()
    BUNDLES.update(dict(bundle_by_cohort))
    SESS[:] = [(coh, s, a) for coh, b in BUNDLES.items() for (s, a) in b['hunt_data'].keys()]

    # release tiles per animal (fallback for sessions whose rt_map is empty)
    rel = {}
    for coh, b in BUNDLES.items():
        for (s, a), tiles in b.get('rt_map', {}).items():
            rel.setdefault(a, set()).update(str(t) for t in tiles)
    REL_BY_ANIMAL.clear()
    REL_BY_ANIMAL.update({a: {t for t in v if t in TILEXY} for a, v in rel.items()})
    return BUNDLES, SESS, REL_BY_ANIMAL
