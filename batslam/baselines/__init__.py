"""Baselines for the comparison asked for in the IEEE Access review (Access-2026-51032).

Both run on the same descriptors, odometry and metrics as BatSLAM 2.0, and return a result
with the fields of ``slam.BatSLAMResult`` so that ``eval.metrics.summarize`` applies unchanged:

  * ``ratslam``: the original BatSLAM, i.e. local view cells, a pose-cell continuous attractor
    network and an experience map with graph relaxation (a port of OpenRatSLAM, Ball et al. 2013);
  * ``seqslam``: SeqSLAM sequence matching (Milford and Wyeth 2012) with every match added to
    the pose graph as a switchable constraint, in its closed form (dynamic covariance scaling,
    Agarwal et al. 2013).

The BatSLAM 2.0 pipeline (``batslam/slam.py``) does not import this package.
"""
