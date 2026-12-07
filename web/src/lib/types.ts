export interface GroupSummaryItem {
  key: string;
  label: string;
  n: number;
  share_pct: number;
  survived: number;
  perished: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
}

export interface AgeBinItem {
  bin: string;
  n: number;
  survived: number;
  perished: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
  is_missing_bin: boolean;
}

export interface DatasetScope {
  source_name: string;
  train_labeled_n: number;
  test_unlabeled_n: number;
  test_labels_available: boolean;
  survived_n: number;
  perished_n: number;
  overall_survival_rate: number;
  overall_wilson_95_ci: [number, number];
  historical_scope_note: string;
}

export interface EvidenceItem {
  id: string;
  title: string;
  formula: string;
  denominator: string;
  sample_size: number;
  metric_summary: string;
  assumptions: string;
  limitations: string;
}

export interface GroupFilterSpec {
  pclass?: "all" | "1" | "2" | "3";
  sex?: "all" | "female" | "male";
  ageBand?:
    | "all"
    | "Child (<=12)"
    | "Teen (13-18)"
    | "Young Adult (19-35)"
    | "Adult (36-55)"
    | "Senior (56+)"
    | "Older (>12)"
    | "Observed Only"
    | "Missing Age";
  embarked?: "all" | "S" | "C" | "Q" | "Missing";
  family?: "all" | "Alone" | "Small (2-4)" | "Large (5+)";
  cabinStatus?: "all" | "Recorded" | "Missing";
}

export interface ComparisonPreset {
  id: string;
  title: string;
  subtitle: string;
  groupA: { label: string; filters: GroupFilterSpec };
  groupB: { label: string; filters: GroupFilterSpec };
  narrative: string;
  caveat: string;
  python_verified: {
    n_a: number;
    surv_a: number;
    n_b: number;
    surv_b: number;
    rate_exposed: number;
    rate_reference: number;
    risk_diff: number;
    rd_95_low: number;
    rd_95_high: number;
    relative_risk: number;
    odds_ratio: number;
    or_95_low: number;
    or_95_high: number;
    fisher_p: number;
  };
}

export interface ClaimVerification {
  claim: string;
  falsification_attempt: string;
  verdict: "Confirmed Under Scrutiny" | "Partially Confounded" | "Refuted / Unresolved" | string;
  denominator: string;
  effect_size: string;
  uncertainty: string;
  statistical_test: string;
  confounding_note: string;
  plain_interpretation: string;
}

export interface HumanDivideCell {
  pclass: number;
  sex: string;
  label: string;
  n: number;
  survived: number;
  perished: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
}

export interface WithinClassORItem {
  stratum: string;
  odds_ratio: number;
  or_ci95: [number, number];
  risk_diff_pp: number;
  fisher_p: number;
  bh_fdr_q: number;
}

export interface HumanDivideData {
  cells: HumanDivideCell[];
  within_class_ors: WithinClassORItem[];
  claim_verification: ClaimVerification;
}

export interface LowessPoint {
  age: number;
  prob: number;
}

export interface LowessCurve {
  id: string;
  label: string;
  sex: string;
  pclass: string | number;
  n: number;
  points: LowessPoint[];
}

export interface ChildVsOlderStratum {
  pclass: number;
  sex: string;
  age_band: string;
  n: number;
  survived: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
}

export interface AgeParadoxData {
  global_mw_p: number;
  global_rank_biserial: number;
  age_mutual_info: number;
  age_abs_spearman: number;
  observed_n: number;
  missing_n: number;
  lowess_curves: LowessCurve[];
  child_vs_older_strata: ChildVsOlderStratum[];
  claim_verification: ClaimVerification;
}

export interface FamilySizePoint {
  family_size: number;
  n: number;
  survived: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
  pclass3_share: number;
}

export interface FamilyByPclassItem {
  pclass: number;
  family_group: string;
  n: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
}

export interface NetworkComponentSummary {
  size_in_train: number;
  n_groups: number;
  mean_survival: number;
  unanimous_rate: number;
}

export interface FamilyNetworkData {
  family_size_curve: FamilySizePoint[];
  family_by_pclass: FamilyByPclassItem[];
  network_metrics: {
    n_multi_components_train: number;
    passengers_in_multi_components: number;
    mixed_sex_groups?: number;
    actual_unanimous_rate: number;
    random_perm_unanimous_mean: number;
    permutation_p: number;
    stratified_perm_unanimous_mean?: number;
    stratified_permutation_p?: number;
    survival_assortativity: number;
    component_summary: NetworkComponentSummary[];
  };
  claim_verification: ClaimVerification;
}

export interface WithinPclassQuartileItem {
  pclass: number;
  quartile: string;
  n: number;
  median_fare_pp: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
  within_class_mw_p: number;
}

export interface Class3InversionItem {
  quartile: string;
  n: number;
  median_fare_pp: number;
  survival_rate: number;
  wilson_low: number;
  wilson_high: number;
  male_pct: number;
  solo_male_pct: number;
  shared_ticket_pct: number;
}

export interface FareParadoxData {
  raw_fare_skewness: number;
  manifest_divisor_note?: string;
  within_pclass_quartiles: WithinPclassQuartileItem[];
  class3_inversion: Class3InversionItem[];
  claim_verification: ClaimVerification;
}

export interface HiddenStructureData {
  embarked_observed_n?: number;
  embarked_missing_n?: number;
  cmh_cs_n?: number;
  embarked_pclass_mix: {
    embarked: string;
    pclass1_pct: number;
    pclass2_pct: number;
    pclass3_pct: number;
  }[];
  embarked_stratified: {
    embarked: string;
    pclass: number;
    n: number;
    survived: number;
    survival_rate: number;
    wilson_low: number;
    wilson_high: number;
  }[];
  cmh_C_vs_S: {
    pooled_or: number;
    or_ci95: [number, number];
    cmh_p: number;
    breslow_day_p: number;
  };
  cmh_C_vs_S_pclass_sex?: {
    pooled_or: number;
    or_ci95: [number, number];
    cmh_p: number;
    breslow_day_p: number;
  };
  omnibus_effects: {
    variable: string;
    n: number;
    cramers_v: number;
    p_value: number;
    bh_fdr_q: number;
    significant: boolean;
  }[];
  vif_table: { feature: string; vif: number | null }[];
  claim_verification: ClaimVerification;
}

export interface MissingEvidenceData {
  within_class_missingness: {
    variable: string;
    pclass: number;
    n_missing: number;
    miss_pct_in_class: number;
    surv_when_missing: number;
    male_pct_missing?: number;
    ci_missing: [number, number];
    n_observed: number;
    surv_when_observed: number;
    male_pct_observed?: number;
    ci_observed: number[];
    fisher_p: number;
  }[];
  cmh_age_pclass_sex?: {
    pooled_or: number;
    or_ci95: [number, number];
    cmh_p: number;
  };
  cmh_cabin_pclass_sex?: {
    pooled_or: number;
    or_ci95: [number, number];
    cmh_p: number;
  };
  train_test_drift: {
    column: string;
    train_missing: number;
    train_pct: number;
    test_missing: number;
    test_pct: number;
    fisher_p: number;
  }[];
  test_omissions: {
    n_test: number;
    n_train: number;
    age_missing_test: number;
    cabin_missing_test: number;
    fare_missing_test: number;
  };
  claim_verification: ClaimVerification;
}

export interface EvidenceRoomData {
  pca_var_4_pct: number;
  best_k: number;
  kmeans_silhouette: number;
  kmeans_bootstrap_ari: number;
  clusters: {
    cluster: number;
    n: number;
    survival_rate: number;
    pct_female: number;
    mean_pclass: number;
    mean_age: number;
    median_fare_pp: number;
    mean_family_size: number;
    pct_has_cabin: number;
  }[];
  cv5_gb_mean_auc: number;
  importance_comparison: {
    feature: string;
    mean_abs_shap: number;
    perm_auc_drop: number;
    perm_auc_std: number;
    rf_gini: number;
  }[];
  reproducibility_note: string;
}

export interface VerdictTierItem {
  title: string;
  evidence: string;
  interpretation: string;
}

export interface FinalVerdictData {
  established: VerdictTierItem[];
  plausible_context: VerdictTierItem[];
  refuted_or_unresolved: VerdictTierItem[];
}

export interface TrainFilterRecord {
  id: number;
  survived: number;
  pclass: number;
  sex: string;
  age: number | null;
  ageBand: string;
  embarked: string;
  family: string;
  cabin: string;
}

export interface TrainManifestRecord {
  id: number;
  name: string;
  survived: number;
  pclass: number;
  sex: string;
  age: number | null;
  ageBand: string;
  title: string;
  embarked: string;
  family: string;
  familySize: number;
  ticket: string;
  ticketGroupSize: number;
  cabin: string;
  fare: number;
  farePerPerson: number;
}

export interface TestManifestRecord {
  id: number;
  name: string;
  survived: null;
  pclass: number;
  sex: string;
  age: number | null;
  ageBand: string;
  title: string;
  embarked: string;
  family: string;
  familySize: number;
  ticket: string;
  ticketGroupSize: number;
  cabin: string;
  fare: number | null;
  farePerPerson: number | null;
}

export interface AtlanticArchivePayload {
  schema_version: string;
  generated_utc: string;
  dataset_scope: DatasetScope;
  chapter01_population: {
    pclass: GroupSummaryItem[];
    sex: GroupSummaryItem[];
    embarked: GroupSummaryItem[];
    family_group: GroupSummaryItem[];
    age_bins: AgeBinItem[];
    age_stats: {
      observed_n: number;
      missing_n: number;
      missing_pct: number;
      missing_in_class3_n: number;
      median: number;
      iqr: [number, number];
      mean: number;
      min: number;
      max: number;
    };
    fare_stats: {
      observed_n: number;
      zero_fare_n: number;
      median_ticket_fare: number;
      median_fare_per_person: number;
      max_ticket_fare: number;
    };
    test_split_metadata: {
      n: number;
      age_missing_n: number;
      cabin_missing_n: number;
      fare_missing_n: number;
      embarked_missing_n: number;
    };
  };
  presets: ComparisonPreset[];
  evidence_registry: Record<string, EvidenceItem>;
  human_divide: HumanDivideData;
  age_paradox: AgeParadoxData;
  family_and_networks: FamilyNetworkData;
  fare_paradox: FareParadoxData;
  hidden_structure: HiddenStructureData;
  missing_evidence: MissingEvidenceData;
  evidence_room: EvidenceRoomData;
  final_verdict: FinalVerdictData;
  records: TrainFilterRecord[];
  test_records?: TestManifestRecord[];
}

export interface PassengerManifestBundle {
  records: TrainManifestRecord[];
  test_records: TestManifestRecord[];
}

export interface ImageProvenanceItem {
  local_path: string;
  commons_title: string;
  commons_page: string;
  resolved_source_url: string;
  author: string;
  date: string;
  license: string;
  alt: string;
  width_px: number;
  height_px: number;
}
