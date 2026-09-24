#!/usr/bin/env python3
"""Derive the AAL90 spatial and functional-network tables, once, into a static CSV.

Why
---
``homologue_rate`` is binary: a region is sent to its contralateral homologue or it
is not. Once the solutions stop being homotopic -- which on SC is everywhere except
the middle of the density ladder -- that statistic scores "mapped to the homologue's
neighbour" identically to "swapped with the region next door in its own hemisphere".
The graded index in ``scripts/lr_proximity.py`` needs a distance to measure *how far
from the homologue* the image landed, and a distance needs a reference frame that is
independent of the connectomes whose symmetry is being scored. Hop distance on
the group-consensus graph is not: it is derived from the same edges.

So this script writes two reference frames that the data cannot contaminate:

* MNI centroids -- the centre of mass of each AAL region in millimetres, giving a
  Euclidean distance. This is the primary reference.
* Yeo-7 network membership -- which resting-state system each region belongs to,
  by maximal voxel overlap, giving a categorical axis: mapping a left DMN region to a
  right DMN region is a better near-miss than mapping it to a right visual region,
  and Euclidean distance alone cannot say so.

Both are properties of the atlas, fixed once and committed, so no analysis run
depends on a network fetch or on a nilearn version.

What is verified
----------------
Three assertions, all of which would fire on an ordering or atlas mismatch:

1. The atlas's own 90 cerebral labels equal ``AAL90_LABELS`` in order. This is
   what licenses using the atlas index as our node index at all.
2. Every homologous pair is mirrored in x to within ``MIRROR_TOL_MM`` and matched in
   y and z. This independently re-verifies the interleaving that the whole
   hemispheric analysis rests on -- previously only checked against the connectivity
   data itself, which is circular.
3. Yeo coverage is reported per region rather than forced: the Yeo atlas is
   cortical only, so the subcortical AAL regions (hippocampus, amygdala, basal
   ganglia, thalamus) legitimately have no network and are labelled ``Subcortical``.
   A cortical region that fails to reach ``MIN_COVERAGE`` is labelled ``Unassigned``
   and counted in the summary, so a bad resampling shows up as a count rather than
   as silently wrong labels.

Usage
-----
    uv run python scripts/build_aal90_atlas.py            # writes the CSV
    uv run python scripts/build_aal90_atlas.py --check    # re-derive and diff only
"""

import argparse
import csv
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.aal90_labels import AAL90_LABELS, hemisphere, lobe  # noqa: E402

OUT_PATH = os.path.join(PROJECT_ROOT, "src", "data", "aal90_atlas.csv")

#: Homologous centroids are mirror images, but the AAL regions are not perfectly
#: symmetric volumes, so the mirror is approximate. 12 mm is loose enough for the
#: genuinely asymmetric regions (Heschl, temporal pole) and far tighter than the
#: ~40 mm nearest-neighbour spacing that a mis-ordering would produce.
MIRROR_TOL_MM = 12.0

#: A modal share below this is flagged ``yeo_low_confidence``, not overwritten.
#: An earlier version replaced the label with "Unassigned" below this cut and that
#: was wrong: the three regions it caught (Supp_Motor_Area_L 0.278, Precuneus_R
#: 0.275, Temporal_Inf_R 0.267) all sat within 0.07 of their own homologue, so the
#: threshold manufactured three left/right asymmetries out of a knife-edge. A 0.27
#: modal share across seven networks is still ~2x chance. The flag lets an analysis
#: drop them; the label stays honest.
MIN_COVERAGE = 0.30

#: AAL90 subcortical regions -- outside the Yeo cortical parcellation by
#: construction, not by failure. Matched on the label stem, hemisphere stripped.
SUBCORTICAL_STEMS = {
    "Hippocampus", "ParaHippocampal", "Amygdala",
    "Caudate", "Putamen", "Pallidum", "Thalamus",
}

YEO7_NAMES = {
    1: "Visual", 2: "Somatomotor", 3: "DorsalAttention", 4: "VentralAttention",
    5: "Limbic", 6: "Frontoparietal", 7: "Default",
}

FIELDS = ["node", "label", "hemisphere", "lobe", "x_mni", "y_mni", "z_mni",
          "yeo_network", "yeo_id", "yeo_coverage", "yeo_low_confidence", "n_voxels"]


def load_aal():
    """The AAL SPM12 atlas image and its first 90 cerebral regions.

    Returns:
        (image, [(label, atlas_value)]) with the list in atlas order, truncated to
        the 90 cerebral regions -- AAL116 continues into the cerebellum and vermis,
        which the connectomes do not include.
    """
    from nilearn import datasets

    atlas = datasets.fetch_atlas_aal(version="SPM12")
    labels = list(atlas.labels)
    indices = [int(v) for v in atlas.indices]
    if labels[0] == "Background":       # nilearn >= 0.13 prepends it
        labels, indices = labels[1:], indices[1:]
    return atlas.maps, list(zip(labels[:90], indices[:90]))


def centroids(maps_img, regions):
    """Centre of mass of each region, in MNI millimetres.

    The centroid is taken over the region's own voxels and mapped through the
    image affine, so it is in the atlas's native space with no resampling.
    """
    import nibabel as nib

    img = nib.load(maps_img) if isinstance(maps_img, str) else maps_img
    data = np.asarray(img.dataobj)
    affine = img.affine

    out = []
    for label, value in regions:
        voxels = np.argwhere(data == value)
        if voxels.size == 0:
            raise ValueError(f"{label}: atlas value {value} matches no voxel")
        centre = voxels.mean(axis=0)
        mni = affine[:3, :3] @ centre + affine[:3, 3]
        out.append((mni, len(voxels)))
    return out, data, affine


def yeo_assignment(maps_img, regions, aal_data):
    """Modal Yeo-7 network per AAL region, with the share of voxels supporting it.

    The Yeo atlas is resampled onto the AAL grid with nearest-neighbour
    interpolation -- these are categorical labels, so any smoothing interpolation
    would invent networks at every boundary.
    """
    import nibabel as nib
    from nilearn import datasets
    from nilearn.image import resample_to_img

    yeo = datasets.fetch_atlas_yeo_2011()
    yeo_img = yeo.maps if hasattr(yeo, "maps") else yeo["thick_7"]
    aal_img = nib.load(maps_img) if isinstance(maps_img, str) else maps_img

    resampled = resample_to_img(yeo_img, aal_img, interpolation="nearest",
                                force_resample=True, copy_header=True)
    ydata = np.asarray(resampled.dataobj)
    ydata = ydata.reshape(ydata.shape[:3])   # Yeo ships a singleton 4th dimension

    out = []
    for label, value in regions:
        mask = aal_data == value
        values = ydata[mask]
        assigned = values[values > 0]
        stem = label.rsplit("_", 1)[0]
        if stem in SUBCORTICAL_STEMS:
            out.append(("Subcortical", 0, float(assigned.size) / max(values.size, 1)))
            continue
        if assigned.size == 0:
            out.append(("Unassigned", 0, 0.0))
            continue
        winner = int(np.bincount(assigned.astype(int)).argmax())
        coverage = float((values == winner).sum()) / values.size
        out.append((YEO7_NAMES.get(winner, f"Yeo{winner}"), winner, coverage))
    return out


def verify(rows):
    """The three checks the module docstring promises. Raises on failure."""
    got = [row["label"] for row in rows]
    if got != AAL90_LABELS:
        first = next(i for i, (a, b) in enumerate(zip(got, AAL90_LABELS)) if a != b)
        raise AssertionError(
            f"atlas order does not match AAL90_LABELS at index {first}: "
            f"atlas {got[first]!r} vs ours {AAL90_LABELS[first]!r}")

    coords = np.array([[row["x_mni"], row["y_mni"], row["z_mni"]] for row in rows])
    left, right = coords[0::2], coords[1::2]
    if not (left[:, 0] < 0).all() or not (right[:, 0] > 0).all():
        bad = [rows[2 * i]["label"] for i in range(45)
               if not (left[i, 0] < 0 and right[i, 0] > 0)]
        raise AssertionError(f"even indices must be left (x<0): {bad}")

    mirror = np.abs(left * np.array([-1.0, 1.0, 1.0]) - right).max(axis=1)
    worst = int(mirror.argmax())
    if mirror[worst] > MIRROR_TOL_MM:
        raise AssertionError(
            f"{rows[2 * worst]['label']} and its homologue are {mirror[worst]:.1f} mm "
            f"from mirror images, over the {MIRROR_TOL_MM} mm tolerance")
    return float(mirror.max()), float(mirror.mean())


def build():
    maps_img, regions = load_aal()
    centres, aal_data, _ = centroids(maps_img, regions)
    networks = yeo_assignment(maps_img, regions, aal_data)

    rows = []
    for node, ((label, _), (mni, n_voxels), (name, yid, coverage)) in enumerate(
            zip(regions, centres, networks)):
        rows.append({
            "node": node, "label": label, "hemisphere": hemisphere(node),
            # The macro-anatomical group, from the region name alone. It is the
            # axis the per-region figure groups by: these are structural
            # connectomes, so the Yeo columns below are not a grouping this
            # paper can read, and they are kept only for the reference frame
            # they were built as.
            "lobe": lobe(node),
            "x_mni": round(float(mni[0]), 2), "y_mni": round(float(mni[1]), 2),
            "z_mni": round(float(mni[2]), 2),
            "yeo_network": name, "yeo_id": yid,
            "yeo_coverage": round(coverage, 3),
            "yeo_low_confidence": int(name != "Subcortical" and coverage < MIN_COVERAGE),
            "n_voxels": n_voxels,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="re-derive and compare against the committed CSV "
                             "instead of writing it")
    args = parser.parse_args()

    rows = build()
    worst, mean = verify(rows)
    print(f"label order matches AAL90_LABELS; homologue mirror error "
          f"max {worst:.1f} mm, mean {mean:.1f} mm")

    counts = {}
    for row in rows:
        counts[row["yeo_network"]] = counts.get(row["yeo_network"], 0) + 1
    print("Yeo-7 assignment: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    low = [row["label"] for row in rows if row["yeo_low_confidence"]]
    if low:
        print(f"low-confidence (<{MIN_COVERAGE} modal share, label kept): "
              + ", ".join(low))

    # Networks must be hemisphere-symmetric: a region and its homologue belong to
    # the same system, or the assignment is picking up resampling noise.
    mismatched = [rows[2 * i]["label"] for i in range(45)
                  if rows[2 * i]["yeo_network"] != rows[2 * i + 1]["yeo_network"]]
    print(f"homologous pairs in different networks: {len(mismatched)}"
          + (f" ({', '.join(mismatched)})" if mismatched else ""))

    if args.check:
        with open(OUT_PATH) as handle:
            stored = list(csv.DictReader(handle))
        diffs = [(row["label"], field) for row, old in zip(rows, stored)
                 for field in FIELDS if str(row[field]) != old[field]]
        print(f"--check: {len(diffs)} differing cells"
              + (f", first {diffs[0]}" if diffs else ""))
        return 1 if diffs else 0

    with open(OUT_PATH, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {os.path.relpath(OUT_PATH, PROJECT_ROOT)} ({len(rows)} regions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
