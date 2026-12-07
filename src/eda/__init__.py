"""Reusable modules for rigorous Exploratory Data Analysis (EDA) on the Titanic dataset."""

from src.eda.data_quality import (
    audit_duplicates_and_anomalies,
    audit_missingness,
    audit_outliers_iqr,
    compute_univariate_profiles,
    generate_stage2_figures,
    profile_structure,
    run_stage2_foundation,
)
from src.eda.export_web_archive import (
    ARCHIVE_SCHEMA_VERSION,
    build_web_archive_payload,
    export_web_archive_json,
)
from src.eda.interactive_and_story import (
    build_interactive_age_fare_scatter,
    build_interactive_hierarchy_sunburst,
    build_interactive_ticket_network,
    generate_stage5_interactive,
    run_stage5_storytelling,
    write_stage5_synthesis_reports,
)
from src.eda.multivariate_discovery import (
    analyze_ticket_network,
    evaluate_feature_candidates_and_ml,
    investigate_nonlinear_and_fare_paradox,
    run_pca_and_clustering,
    run_stage4_discovery,
)
from src.eda.relationship_analysis import (
    categorical_survival_inference,
    numeric_bivariate_and_correlations,
    pairwise_effect_sizes,
    prepare_analysis_frame,
    run_stage3_relationships,
    simpsons_paradox_and_interactions,
)

__all__ = [
    "ARCHIVE_SCHEMA_VERSION",
    "analyze_ticket_network",
    "audit_duplicates_and_anomalies",
    "audit_missingness",
    "audit_outliers_iqr",
    "build_interactive_age_fare_scatter",
    "build_interactive_hierarchy_sunburst",
    "build_interactive_ticket_network",
    "build_web_archive_payload",
    "categorical_survival_inference",
    "compute_univariate_profiles",
    "evaluate_feature_candidates_and_ml",
    "export_web_archive_json",
    "generate_stage2_figures",
    "generate_stage5_interactive",
    "investigate_nonlinear_and_fare_paradox",
    "numeric_bivariate_and_correlations",
    "pairwise_effect_sizes",
    "prepare_analysis_frame",
    "profile_structure",
    "run_pca_and_clustering",
    "run_stage2_foundation",
    "run_stage3_relationships",
    "run_stage4_discovery",
    "run_stage5_storytelling",
    "simpsons_paradox_and_interactions",
    "write_stage5_synthesis_reports",
]
