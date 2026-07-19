"""
Generic helper utilities.

The original notebook does not define any standalone helper function that
is independent of a specific pipeline stage (data loading, preprocessing,
feature selection, clustering, modeling, or visualization) — every function
in the notebook belongs naturally to one of those other modules, where it
has been placed.

Per the refactor rules ("Only helper functions that already exist in the
notebook" / "do not invent new helper functions"), this module intentionally
contains no functions. It is kept as an empty extension point so future,
genuinely cross-cutting utilities have an obvious home without needing to
be shoehorned into one of the pipeline-stage modules.
"""
