"""
arena.visits — release-tile resolution.

TRIMMED COPY. Only what plots_manuscript_hscam_pose_6i.ipynb reaches is kept;
the untrimmed module lives in ns_sandbox (commit in ../ARENA_VERSION.txt).

The notebook uses exactly one function from this module,
build_release_tiles_map. The whole visit-DETECTION half of the original --
get_tile_visits, detect_tile_bouts, build_tile_visits_cache,
build_release_visits, build_corner_bouts -- is removed, because the notebook
defines its own visit detector in section 0.6 (detect_visits / qualify_visits)
and uses that instead. Two visit definitions existed; this notebook never used
arena's. Worth reconciling if these are ever unified.

build_release_tiles_map(ccf_files, *, use_own_for=None, use_donor_for=None,
                          donor_keys=None, priority='first')
    Per-session release-tile lookup with an explicit policy. Sessions in
    `use_own_for` read tiles from their own raw CSV; sessions in
    `use_donor_for` borrow from a same-animal donor in `donor_keys`. With no
    flags, every session uses its own -- which is what the notebook does.
"""


from arena.io import get_release_tiles


# =============================================================================
# 6. Release tile resolution
# =============================================================================
def build_release_tiles_map(ccf_files, *,
                              use_own_for=None,
                              use_donor_for=None,
                              donor_keys=None,
                              priority='first',
                              verbose=False):
    """
    Build a per-session release-tile map.

    Two policies per session, controlled by the caller:
      * "use own"   — read rel_tile_location_name from this session's raw CSV
      * "use donor" — borrow tiles from another session of the same animal
                       (chronologically first/last donor in `donor_keys`)

    A session in neither group gets an empty list. A session in both groups
    is treated as "use own" (own takes precedence — no automatic fallback to
    donor for sessions that explicitly use their own).

    Default: if neither use_own_for nor use_donor_for is given, every session
    uses its own tiles (matches the original notebook behavior).

    Why two policies?
        For hunting/early_hunting sessions, the rel_tile_location_name field
        is meaningful — it lists the tiles the cricket actually occupied.
        For exploration sessions, that field may exist in the CSV but isn't
        biologically meaningful (no crickets, no chirps). To compare release-
        tile occupancy across cohorts, exploration sessions can be matched
        to a same-animal hunting session and borrow those tile locations.

    Parameters
    ----------
    ccf_files : dict[(sess, ani) -> Path]
    use_own_for : iterable of (sess, ani) | None
        Sessions whose own rel_tile_location_name to use. None and
        use_donor_for is None too -> all sessions use their own.
    use_donor_for : iterable of (sess, ani) | None
        Sessions to fill from a same-animal donor. The animal must have a
        non-empty donor in donor_keys for filling to occur; otherwise the
        session gets an empty list.
    donor_keys : iterable of (sess, ani) | None
        Pool of donor sessions. Required if use_donor_for is given.
        Donors must have non-empty tiles in their own raw CSV.
    priority : 'first' | 'last'
        Tie-break when an animal has multiple donors. 'first' = chronologic-
        ally earliest (smallest session string), 'last' = latest.
    verbose : bool
        Print per-session policy decisions.

    Returns
    -------
    dict[(sess, ani) -> list[str]]
    """
    if priority not in ('first', 'last'):
        raise ValueError(f"priority must be 'first' or 'last', got {priority!r}")

    all_keys = list(ccf_files.keys())
    own_set   = set(use_own_for)   if use_own_for   is not None else None
    donor_set = set(use_donor_for) if use_donor_for is not None else set()

    # Default policy: if nothing specified, use own for every session.
    if own_set is None and not donor_set:
        own_set = set(all_keys)

    # If donor policy is in play, validate inputs.
    if donor_set and donor_keys is None:
        raise ValueError(
            "donor_keys must be provided when use_donor_for is set "
            "(it specifies which sessions can serve as donors)")
    donor_pool = set(donor_keys) if donor_keys is not None else set()

    # Build the donor lookup: animal -> chronologically-sorted [(sess, tiles)]
    by_animal = {}
    if donor_set:
        for key in donor_pool:
            sess, ani = key
            if key not in ccf_files:
                continue
            tiles = get_release_tiles(ccf_files[key])
            if not tiles:
                continue
            by_animal.setdefault(ani, []).append((sess, tiles))
        for ani in by_animal:
            by_animal[ani].sort()  # chronological by session string

    rt_map = {}
    n_own = n_donor = n_empty = 0
    for key in all_keys:
        sess, ani = key
        # "use own" takes precedence if the session is in both groups
        if own_set and key in own_set:
            rt_map[key] = get_release_tiles(ccf_files[key])
            if rt_map[key]:
                n_own += 1
            else:
                n_empty += 1
            if verbose:
                print(f"  own:    {ani}/{sess[-8:]}  -> {rt_map[key]}")
            continue

        if key in donor_set:
            donors = by_animal.get(ani, [])
            if not donors:
                rt_map[key] = []
                n_empty += 1
                if verbose:
                    print(f"  donor:  {ani}/{sess[-8:]}  -> [] (no donor for animal)")
                continue
            donor_sess, donor_tiles = donors[0] if priority == 'first' else donors[-1]
            rt_map[key] = list(donor_tiles)
            n_donor += 1
            if verbose:
                print(f"  donor:  {ani}/{sess[-8:]}  -> {rt_map[key]} "
                      f"(from {donor_sess[-8:]})")
            continue

        # Neither group
        rt_map[key] = []
        n_empty += 1
        if verbose:
            print(f"  none:   {ani}/{sess[-8:]}  -> [] (no policy)")

    print(f"build_release_tiles_map: {len(rt_map)} sessions  "
          f"({n_own} own, {n_donor} donor-filled, {n_empty} empty)")
    return rt_map
