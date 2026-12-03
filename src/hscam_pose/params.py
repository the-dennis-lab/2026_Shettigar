"""hscam_pose.params — the canonical science parameters.

These define the analysis.  They are the values the notebook carried in its §0.3
(and §0.11 / §0.15), moved here unchanged.  Several functions take them as DEFAULT
ARGUMENTS, which Python fixes when the function is defined, so they must be set
here, before those functions are imported — changing them from the notebook
afterwards would not reach every function.  To change one, edit this file and
restart the kernel.

Needs arena.config, so import this only after hscam_pose.paths.setup() has run.
"""
from arena import config

# ============================================================================
# CANONICAL SCIENCE PARAMETERS
# ============================================================================
# --- chirp-bout clustering (radius + gap; applied to LEFTOVER chirps, see §3) ---
CHIRP_RADIUS_MM = 30.0     # merge chirps while animal stays within this of anchor
CHIRP_GAP_S     = 3.0      # ...and the inter-chirp gap is under this

# --- rear claim on chirps (see §3, Rule A) ---
# A chirp belongs to a rear iff its time lies INSIDE the rear's span.
# tau = 0: no temporal tolerance, no distance test. Not a free choice — chirps
# INSIDE rears are enriched 1.85x over time-matched chance (median z = 8.0, all
# 6 animals > 1.6), but every marginal shell OUTSIDE the span (0-0.5s ... 8-12s)
# came in at enrichment <= 0.89, i.e. AT OR BELOW chance. No spillover to catch.
REAR_CLAIM_TAU_S = 0.0     # do not change without re-running the enrichment test

# --- visits ---
PROX_RADIUS   = config.proximity_radius       # zaber units ("on-tile")
MIN_VISIT_S   = config.MIN_VISIT_DURATION     # s, minimum dwell to count as a visit

# --- triggers / epochs ---
POST_TRIGGER_S = 30.0      # excluded after each catch (consumption; tile re-arms)

# --- transitions ---
MAX_IEI_S = 60.0           # transitions with a larger gap are not counted

# --- silent rears ---
# 68% of rear bouts (6,920 / 10,201 in hunting) contain NO chirp.
INCLUDE_SILENT_REARS = False    # True -> emit them as an 'R' state

# --- cohorts, animals, colours: see CONFIG (§0.2) ---

# --- state alphabet (see §3) -------------------------------------------------
# TRANSITION states. C_in is NOT here: a chirp bout inside a V_rel is bookkeeping
# (it is counted), but it never enters a transition. There is ONE alphabet.
_R = ['R'] if INCLUDE_SILENT_REARS else []
STATES_TRANS     = _R + ['RC', 'V_rel', 'V_other', 'C_out']
STATES_COLLAPSED = STATES_TRANS          # back-compat alias
STATES_ALL       = STATES_TRANS + ['C_in']   # every emitted label (for counting)

SCOL = {'RC': '#8E44AD', 'V_rel': '#C0392B', 'V_other': '#7F8C8D',
        'C_in': '#E67E22', 'C_out': '#27AE60', 'T': '#000000', 'R': '#BDC3C7'}

# --- derived from arena.config ----------------------------------------------
ZMM   = config.ZABER_PER_MM
PR2   = PROX_RADIUS ** 2

# --- merging labeller --------------------------------------------------------
GROOM_MIN_S = 2.5
VISIT_BY    = 'midpoint'
NEW_LABELS  = ['grooming_eating', 'rear_chirp', 'visit_chirp', 'chirp_outside_release']
ECOLOR = {'grooming_eating':'#16a085','rear_chirp':'#8E44AD','visit_chirp':'#C0392B','chirp_outside_release':'#95a5a6'}

# --- peri-trigger occupancy window (F7 / F8) ---------------------------------
PRE, POST, DT, BUFFER = 120.0, 3.0, 0.5, 30.0


def describe():
    """Print the parameters, as the notebook's §0.3 cell used to."""
    print(f"chirp clustering : radius={CHIRP_RADIUS_MM:.0f} mm, gap={CHIRP_GAP_S:.0f} s")
    print(f"rear claim       : containment (tau={REAR_CLAIM_TAU_S:.0f}s, no distance test)")
    print(f"visit            : within {PROX_RADIUS} zaber ({PROX_RADIUS/ZMM:.0f} mm) "
          f"for >= {MIN_VISIT_S}s")
    print(f"tile check      : >=1 RAW chirp inside the visit span (rear + sound OR bout-chirp)")
    print(f"transition states: {STATES_TRANS}   (C_in excluded by design)")
