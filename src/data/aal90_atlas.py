"""Spatial and functional-network reference frames for AAL90.

The table is static, committed as ``aal90_atlas.csv``, and rebuilt only by
``scripts/build_aal90_atlas.py``. Nothing here fetches anything, so no analysis run
depends on network access or on a nilearn version.

Why two frames
--------------
A permutation that misses the contralateral homologue can miss it by a millimetre or
by a hemisphere, and ``homologue_rate`` cannot tell the difference. Grading the miss
needs a distance, and the distance must not come from the connectomes being scored --
hop distance on the group-consensus graph is circular in exactly that way.

* ``mni_distance()`` -- Euclidean between region centroids, in millimetres. Primary.
* ``same_network()`` -- Yeo-7 membership, an indicator. A left DMN region sent to a
  right DMN region is a better near-miss than one sent to a right visual region, and
  Euclidean distance cannot express that: the two candidates may be equidistant.

The Yeo axis carries a caveat the spatial one does not. The Yeo parcellation is
cortical, so the 14 subcortical AAL regions are labelled ``Subcortical`` -- a
category, not a network, and ``same_network`` between two subcortical regions is
therefore a much weaker statement than between two cortical ones. Use
``is_cortical()`` to restrict when that matters.
"""

import csv
import os
from functools import lru_cache

import numpy as np

_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aal90_atlas.csv")

#: Modal-share floor below which the Yeo label is flagged rather than trusted. The
#: label is still the modal one; see the builder for why it is not overwritten.
LOW_CONFIDENCE_FLAG = "yeo_low_confidence"


@lru_cache(maxsize=1)
def load_atlas():
    """The table as a list of 90 dicts, indexed by node."""
    with open(_CSV) as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 90:
        raise ValueError(f"{_CSV}: expected 90 regions, found {len(rows)}")
    for index, row in enumerate(rows):
        if int(row["node"]) != index:
            raise ValueError(f"{_CSV}: row {index} has node {row['node']}; the file "
                             f"must be in node order")
        row["x_mni"] = float(row["x_mni"])
        row["y_mni"] = float(row["y_mni"])
        row["z_mni"] = float(row["z_mni"])
        row["yeo_coverage"] = float(row["yeo_coverage"])
        row[LOW_CONFIDENCE_FLAG] = bool(int(row[LOW_CONFIDENCE_FLAG]))
    return tuple(rows)


@lru_cache(maxsize=1)
def mni_coords():
    """(90, 3) array of region centroids in MNI millimetres."""
    return np.array([[r["x_mni"], r["y_mni"], r["z_mni"]] for r in load_atlas()])


@lru_cache(maxsize=1)
def mni_distance():
    """(90, 90) Euclidean distance between centroids, in millimetres."""
    coords = mni_coords()
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


@lru_cache(maxsize=1)
def yeo_networks():
    """Per-region Yeo-7 name, with ``Subcortical`` for the 14 non-cortical regions."""
    return tuple(r["yeo_network"] for r in load_atlas())


@lru_cache(maxsize=1)
def is_cortical():
    """(90,) boolean mask: regions the Yeo parcellation actually covers."""
    return np.array([n != "Subcortical" for n in yeo_networks()])


@lru_cache(maxsize=1)
def same_network():
    """(90, 90) boolean: do two regions share a Yeo-7 network.

    ``Subcortical`` matches ``Subcortical``, which is a category rather than a
    network -- mask with :func:`is_cortical` where that distinction matters.
    """
    names = np.array(yeo_networks())
    return names[:, None] == names[None, :]


@lru_cache(maxsize=1)
def lobes():
    """Per-region macro-anatomical group, the atlas's own anatomy.

    This is the axis the per-region figure groups by. The Yeo columns above are a
    resting-state clustering and are not read by the structural-connectome
    analysis; they remain because the reference frame they were built as is part
    of the atlas record.
    """
    return tuple(r["lobe"] for r in load_atlas())
