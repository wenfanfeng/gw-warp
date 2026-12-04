"""Display orders for current and earlier warp manuscripts."""

PUBLICATION_LAYOUT_VERSION = "na-warp-story-2026-10-25"

FIGURES = (
    ("fig:tracers", "Main/Figure1_DWD_warp_tracers.pdf", "Main/Figure1_DWD_warp_tracers.pdf"),
    ("fig:noisy", "Main/Figure2_noisy_M3_reconstruction.pdf", "Main/Figure2_noisy_M3_reconstruction.pdf"),
    ("fig:native", "Main/Figure3_native_warp.pdf", "Main/Figure3_native_warp.pdf"),
    ("ed:quality", "ExtendedData/ED_Figure1_source_quality_and_network.pdf", "ExtendedData/ED_Figure7_source_quality_and_network.pdf"),
    ("ed:asimov-parameters", "ExtendedData/ED_Figure2_Asimov_parameter_closure.pdf", "ExtendedData/ED_Figure1_Asimov_parameter_closure.pdf"),
    ("ed:asimov-curves", "ExtendedData/ED_Figure3_Asimov_recovery.pdf", "ExtendedData/ED_Figure2_Asimov_recovery.pdf"),
    ("ed:noisy-marginals", "ExtendedData/ED_Figure4_noisy_M3_marginals.pdf", "ExtendedData/ED_Figure3_noisy_M3_marginals.pdf"),
    ("ed:noisy-joint", "ExtendedData/ED_Figure5_noisy_M3_joint_posteriors.pdf", "ExtendedData/ED_Figure4_noisy_M3_joint_posteriors.pdf"),
    ("ed:native-marginals", "ExtendedData/ED_Figure6_native_parameter_marginals.pdf", "ExtendedData/ED_Figure5_native_parameter_marginals.pdf"),
    ("ed:vertical", "ExtendedData/ED_Figure7_native_vertical_estimands.pdf", "ExtendedData/ED_Figure6_native_vertical_estimands.pdf"),
    ("ed:numerics", "ExtendedData/ED_Figure8_selection_numerical_audits.pdf", "ExtendedData/ED_Figure8_selection_numerical_audits.pdf"),
    ("supp:evidence", "Supplement/Supp_Figure1_H0_H3_model_comparison.pdf", "Supplement/Supp_Figure1_H0_H3_model_comparison.pdf"),
    ("supp:precision", "Supplement/Supp_Figure2_conditional_warp_precision.pdf", "Supplement/Supp_Figure4_conditional_warp_precision.pdf"),
    ("supp:tails", "Supplement/Supp_Figure3_vertical_tail_adequacy.pdf", "Supplement/Supp_Figure2_vertical_tail_adequacy.pdf"),
    ("supp:ages", "Supplement/Supp_Figure4_simulation_age_context.pdf", "Supplement/Supp_Figure3_simulation_age_context.pdf"),
)

FIGURE_ORDER = tuple(target for _, target, _ in FIGURES)
FIGURE_RANK = {path: i for i, path in enumerate(FIGURE_ORDER)}
TABLE_INPUTS = ("tables/noisy_parameters.tex", "tables/model_comparison.tex")

CURRENT_LAYOUT_VERSION = "na-native-mixture-2026-11"
CURRENT_FIGURES = (
    *((label, target) for label, target, _ in FIGURES[:9]),
    ("ed:numerics", "ExtendedData/ED_Figure7_selection_numerical_audits.pdf"),
    ("supp:precision", "Supplement/Supp_Figure2_conditional_warp_precision.pdf"),
    ("supp:native-profiles", "Supplement/Supp_Figure3_native_profile_comparison.pdf"),
)
CURRENT_FIGURE_ORDER = tuple(target for _, target in CURRENT_FIGURES)
CURRENT_TABLES = ("tab:noisy", "tab:evidence", "tab:production")


def display_order(paths):
    """Order an available subset; reject accidental extra or legacy displays."""
    paths = list(paths)
    unknown = set(paths) - FIGURE_RANK.keys()
    if unknown:
        raise ValueError(f"Unknown manuscript figures: {sorted(unknown)}")
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate manuscript figures.")
    return sorted(paths, key=FIGURE_RANK.__getitem__)
