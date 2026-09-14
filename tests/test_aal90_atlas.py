"""The AAL90 spatial and Yeo tables, which every graded-proximity number rests on.

``src/data/aal90_atlas.csv`` is committed rather than fetched, so nothing at run time
would notice if it were truncated, reordered, or rebuilt against a different atlas.
These tests are that noticing. The mirror check is the important one: it verifies the
interleaved ordering from *anatomy*, independently of the connectivity data that
``aal90_labels`` verifies it from, so the two cannot be wrong in the same direction.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.aal90_atlas import (  # noqa: E402
    is_cortical, load_atlas, mni_coords, mni_distance, same_network, yeo_networks)
from src.data.aal90_labels import AAL90_LABELS, homotopic_permutation  # noqa: E402

#: Same tolerance the builder enforces; see scripts/build_aal90_atlas.py.
MIRROR_TOL_MM = 12.0


def test_table_is_ninety_regions_in_label_order():
    assert [row["label"] for row in load_atlas()] == AAL90_LABELS


def test_even_indices_are_left_odd_are_right():
    x = mni_coords()[:, 0]
    assert (x[0::2] < 0).all(), "even indices must be left-hemisphere"
    assert (x[1::2] > 0).all(), "odd indices must be right-hemisphere"


def test_homologues_are_mirror_images():
    """The interleaving, verified from anatomy rather than from the connectomes.

    ``aal90_labels`` justifies pi_LR by its S' on the 15% graphs, which is circular
    if the question is whether the ordering is right. Centroid geometry is not.
    """
    coords = mni_coords()
    left, right = coords[0::2], coords[1::2]
    error = np.abs(left * np.array([-1.0, 1.0, 1.0]) - right).max(axis=1)
    worst = int(error.argmax())
    assert error[worst] <= MIRROR_TOL_MM, (
        f"{AAL90_LABELS[2 * worst]} is {error[worst]:.1f} mm from its homologue's "
        f"mirror image")


def test_pi_lr_is_the_nearest_mirror_assignment():
    """Reflecting a region across the midline lands nearer its homologue than any
    other region -- so pi_LR is what a spatial distance would recover on its own."""
    coords = mni_coords()
    mirrored = coords * np.array([-1.0, 1.0, 1.0])
    distance = np.linalg.norm(mirrored[:, None, :] - coords[None, :, :], axis=-1)
    nearest = distance.argmin(axis=1)
    lr = np.array(homotopic_permutation(90))
    disagreements = int((nearest != lr).sum())
    assert disagreements <= 2, (
        f"{disagreements} regions' mirror image is nearer some other region than "
        f"their homologue: {[AAL90_LABELS[i] for i in np.flatnonzero(nearest != lr)]}")


def test_distance_matrix_is_a_metric_shape():
    D = mni_distance()
    assert D.shape == (90, 90)
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0.0)
    assert (D[~np.eye(90, dtype=bool)] > 0).all()


def test_subcortical_regions_are_labelled_not_forced_into_a_network():
    """Yeo is a cortical parcellation; the 14 subcortical AAL regions have no
    network and must say so rather than being assigned the nearest one."""
    networks = np.array(yeo_networks())
    assert (networks == "Subcortical").sum() == 14
    assert is_cortical().sum() == 76
    for index, name in enumerate(networks):
        if name == "Subcortical":
            assert networks[index ^ 1] == "Subcortical", (
                f"{AAL90_LABELS[index]} is subcortical but its homologue is not")


def test_network_membership_is_symmetric_and_nearly_homologue_consistent():
    matrix = same_network()
    assert np.array_equal(matrix, matrix.T)
    assert matrix.diagonal().all()
    networks = np.array(yeo_networks())
    mismatched = [AAL90_LABELS[2 * i] for i in range(45)
                  if networks[2 * i] != networks[2 * i + 1]]
    # Supplementary motor area straddles a Yeo boundary and its two halves take
    # different modal networks; anything beyond that is a resampling fault.
    assert len(mismatched) <= 1, f"homologous pairs in different networks: {mismatched}"


def test_chance_same_network_rate_is_the_documented_baseline():
    """The network rates in lr_proximity are meaningless without this number, and
    it moves whenever the assignment does."""
    matrix = same_network()
    chance = float(matrix.sum(axis=1).mean() / 90)
    assert chance == pytest.approx(0.146, abs=0.01)
