"""AAL90 region labels in the interleaved left/right order.

What is verified and what is not
--------------------------------
The pairing is verified from the connectivity data itself, not taken on
trust: the homotopic permutation ``[1, 0, 3, 2, ...]`` scores S' = 0.065 on the
15%-density graphs against 0.287 for random permutations, so consecutive
even/odd index pairs really are left/right homologues in these matrices
(``scripts/prepare_real_graphs.py`` documents the measurement).

The names below are the standard AAL90 ordering as distributed with the
atlas. They were *not* cross-checked against the release these particular
matrices come from, because the released matrices are unlabelled. Every analysis
therefore keys on the node index; labels are presentation only, used to annotate
the per-node agreement figure. If a label ever has to carry an inferential claim,
verify it against the dataset's own region table first.
"""

#: Region names, index 0..89. Even indices are left-hemisphere, odd indices are
#: the corresponding right-hemisphere homologue.
AAL90_LABELS = [
    "Precentral_L", "Precentral_R",
    "Frontal_Sup_L", "Frontal_Sup_R",
    "Frontal_Sup_Orb_L", "Frontal_Sup_Orb_R",
    "Frontal_Mid_L", "Frontal_Mid_R",
    "Frontal_Mid_Orb_L", "Frontal_Mid_Orb_R",
    "Frontal_Inf_Oper_L", "Frontal_Inf_Oper_R",
    "Frontal_Inf_Tri_L", "Frontal_Inf_Tri_R",
    "Frontal_Inf_Orb_L", "Frontal_Inf_Orb_R",
    "Rolandic_Oper_L", "Rolandic_Oper_R",
    "Supp_Motor_Area_L", "Supp_Motor_Area_R",
    "Olfactory_L", "Olfactory_R",
    "Frontal_Sup_Medial_L", "Frontal_Sup_Medial_R",
    "Frontal_Med_Orb_L", "Frontal_Med_Orb_R",
    "Rectus_L", "Rectus_R",
    "Insula_L", "Insula_R",
    "Cingulum_Ant_L", "Cingulum_Ant_R",
    "Cingulum_Mid_L", "Cingulum_Mid_R",
    "Cingulum_Post_L", "Cingulum_Post_R",
    "Hippocampus_L", "Hippocampus_R",
    "ParaHippocampal_L", "ParaHippocampal_R",
    "Amygdala_L", "Amygdala_R",
    "Calcarine_L", "Calcarine_R",
    "Cuneus_L", "Cuneus_R",
    "Lingual_L", "Lingual_R",
    "Occipital_Sup_L", "Occipital_Sup_R",
    "Occipital_Mid_L", "Occipital_Mid_R",
    "Occipital_Inf_L", "Occipital_Inf_R",
    "Fusiform_L", "Fusiform_R",
    "Postcentral_L", "Postcentral_R",
    "Parietal_Sup_L", "Parietal_Sup_R",
    "Parietal_Inf_L", "Parietal_Inf_R",
    "SupraMarginal_L", "SupraMarginal_R",
    "Angular_L", "Angular_R",
    "Precuneus_L", "Precuneus_R",
    "Paracentral_Lobule_L", "Paracentral_Lobule_R",
    "Caudate_L", "Caudate_R",
    "Putamen_L", "Putamen_R",
    "Pallidum_L", "Pallidum_R",
    "Thalamus_L", "Thalamus_R",
    "Heschl_L", "Heschl_R",
    "Temporal_Sup_L", "Temporal_Sup_R",
    "Temporal_Pole_Sup_L", "Temporal_Pole_Sup_R",
    "Temporal_Mid_L", "Temporal_Mid_R",
    "Temporal_Pole_Mid_L", "Temporal_Pole_Mid_R",
    "Temporal_Inf_L", "Temporal_Inf_R",
]

assert len(AAL90_LABELS) == 90, "AAL90 label list must have 90 entries"


def homotopic_permutation(n: int = 90):
    """The left-right homotopic mapping pi_LR as a permutation vector.

    ``pi_LR(i) = i + 1`` for even ``i`` and ``i - 1`` for odd ``i``: each region
    is sent to its contralateral homologue. It is an involution with no fixed
    points, so its S' denominator is the full ``n(n-1)``.
    """
    if n % 2:
        raise ValueError(f"an interleaved parcellation needs an even n, got {n}")
    return [i + 1 if i % 2 == 0 else i - 1 for i in range(n)]


def hemisphere(index: int) -> str:
    """'L' for even indices, 'R' for odd ones."""
    return "L" if index % 2 == 0 else "R"


#: Macro-anatomical grouping of the 45 homologous pairs, keyed by the region stem
#: (the label without its ``_L``/``_R`` suffix). This is a property of the atlas's
#: own anatomy, derived from nothing but the region names, and it is what the
#: per-region figure groups its rows by. A functional parcellation is deliberately
#: not used there: the graphs being scored are structural connectomes, so a
#: resting-state clustering would import a modality the analysis never touches.
AAL90_LOBES = {
    "Precentral": "Frontal",
    "Frontal_Sup": "Frontal",
    "Frontal_Sup_Orb": "Frontal",
    "Frontal_Mid": "Frontal",
    "Frontal_Mid_Orb": "Frontal",
    "Frontal_Inf_Oper": "Frontal",
    "Frontal_Inf_Tri": "Frontal",
    "Frontal_Inf_Orb": "Frontal",
    "Rolandic_Oper": "Frontal",
    "Supp_Motor_Area": "Frontal",
    "Olfactory": "Frontal",
    "Frontal_Sup_Medial": "Frontal",
    "Frontal_Med_Orb": "Frontal",
    "Rectus": "Frontal",
    "Paracentral_Lobule": "Frontal",
    "Insula": "Insula and limbic",
    "Cingulum_Ant": "Insula and limbic",
    "Cingulum_Mid": "Insula and limbic",
    "Cingulum_Post": "Insula and limbic",
    "Hippocampus": "Insula and limbic",
    "ParaHippocampal": "Insula and limbic",
    "Amygdala": "Insula and limbic",
    "Calcarine": "Occipital",
    "Cuneus": "Occipital",
    "Lingual": "Occipital",
    "Occipital_Sup": "Occipital",
    "Occipital_Mid": "Occipital",
    "Occipital_Inf": "Occipital",
    "Fusiform": "Occipital",
    "Postcentral": "Parietal",
    "Parietal_Sup": "Parietal",
    "Parietal_Inf": "Parietal",
    "SupraMarginal": "Parietal",
    "Angular": "Parietal",
    "Precuneus": "Parietal",
    "Caudate": "Subcortical",
    "Putamen": "Subcortical",
    "Pallidum": "Subcortical",
    "Thalamus": "Subcortical",
    "Heschl": "Temporal",
    "Temporal_Sup": "Temporal",
    "Temporal_Pole_Sup": "Temporal",
    "Temporal_Mid": "Temporal",
    "Temporal_Pole_Mid": "Temporal",
    "Temporal_Inf": "Temporal",
}

#: Row order of the anatomical groups, front to back and then inward.
AAL90_LOBE_ORDER = ["Frontal", "Insula and limbic", "Temporal", "Parietal",
                    "Occipital", "Subcortical"]

assert set(AAL90_LOBES.values()) == set(AAL90_LOBE_ORDER)
assert len(AAL90_LOBES) == 45, "every homologous pair needs exactly one group"
assert {lab[:-2] for lab in AAL90_LABELS} == set(AAL90_LOBES), \
    "the lobe table and the label list must name the same regions"


def lobe(index: int) -> str:
    """The macro-anatomical group of node ``index``."""
    return AAL90_LOBES[AAL90_LABELS[index][:-2]]
