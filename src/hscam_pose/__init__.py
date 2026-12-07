"""hscam_pose — the processing behind Figure_2_3_4_associated_supplementary.ipynb.

Everything the notebook used to define in its "Part 0" lives here, moved out of the
notebook WITHOUT changing a line of the calculations:

    paths     find the data tree, load the arena, make the output folder
    params    the canonical science parameters (thresholds, windows)
    state     the loaded data shared between modules (BUNDLES, SESS, ...)
    pipeline  load sessions through arena, with the on-disk cache; lookups
    bouts     chirp bouts, visits, the merging labeller, per-session processing
    engaged   v2 engaged-bout construction
    plotting  the shared figure helpers

Import order matters once: call paths.setup() before importing params / bouts /
pipeline, because those read arena.config.  The notebook's first cell does this.
Nothing is imported here on purpose.
"""
