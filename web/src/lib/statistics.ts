import type { GroupFilterSpec, TrainFilterRecord } from "./types";

const Z_95 = 1.959963984540054;
const SMALL_SAMPLE_THRESHOLD = 15;

export interface CohortMetrics {
  n: number;
  survived: number;
  perished: number;
  ageMissingCount: number;
  cabinMissingCount: number;
  rate: number;
  wilsonLow: number;
  wilsonHigh: number;
  smallSampleWarning: boolean;
}

export interface GroupComparisonResult {
  groupA: CohortMetrics;
  groupB: CohortMetrics;
  overlapCount: number;
  isValidDisjointComparison: boolean;
  riskDiffPp: number;
  rdLowPp: number;
  rdHighPp: number;
  relativeRisk: number | null;
  oddsRatio: number;
  orLow: number;
  orHigh: number;
  fisherP: number;
  hasZeroCellCorrection: boolean;
}

/**
 * Exact two-sided 95% Wilson score binomial confidence interval, matching
 * statsmodels.stats.proportion.proportion_confint(alpha=0.05, method="wilson").
 */
export function wilsonCI(successes: number, total: number, z: number = Z_95): [number, number] {
  if (total <= 0) {
    return [Number.NaN, Number.NaN];
  }
  const p = successes / total;
  const z2 = z * z;
  const denom = 1 + z2 / total;
  const center = p + z2 / (2 * total);
  const half = z * Math.sqrt((p * (1 - p)) / total + z2 / (4 * total * total));
  return [Math.max(0, (center - half) / denom), Math.min(1, (center + half) / denom)];
}

/**
 * Exact two-sided 2x2 Fisher exact test using exact log-factorial table summation
 * (matching scipy.stats.fisher_exact([[a1, a0], [b1, b0]], alternative="two-sided")).
 */
export function fisherExact2x2(a1: number, a0: number, b1: number, b0: number): number {
  const r1 = a1 + a0;
  const r2 = b1 + b0;
  const c1 = a1 + b1;
  const c2 = a0 + b0;
  const n = r1 + r2;
  if (n <= 0 || r1 === 0 || r2 === 0 || c1 === 0 || c2 === 0) {
    return 1.0;
  }

  const logFact = new Float64Array(n + 1);
  for (let i = 1; i <= n; i += 1) {
    logFact[i] = logFact[i - 1] + Math.log(i);
  }

  const logHyper = (x: number): number =>
    logFact[r1] +
    logFact[r2] +
    logFact[c1] +
    logFact[c2] -
    logFact[n] -
    logFact[x] -
    logFact[r1 - x] -
    logFact[c1 - x] -
    logFact[r2 - (c1 - x)];

  const minX = Math.max(0, c1 - r2);
  const maxX = Math.min(r1, c1);
  const logPObs = logHyper(a1);
  const pObs = Math.exp(logPObs);
  const maxAllowedP = pObs * (1 + 1e-7);

  let sum = 0;
  for (let x = minX; x <= maxX; x += 1) {
    const px = Math.exp(logHyper(x));
    if (px <= maxAllowedP) {
      sum += px;
    }
  }
  return Math.min(1.0, Math.max(0.0, sum));
}

export function filterRecords<T extends TrainFilterRecord>(
  records: T[],
  filters: GroupFilterSpec,
): T[] {
  return records.filter((rec) => {
    if (filters.pclass && filters.pclass !== "all" && rec.pclass !== Number(filters.pclass)) {
      return false;
    }
    if (filters.sex && filters.sex !== "all" && rec.sex !== filters.sex) {
      return false;
    }
    if (filters.embarked && filters.embarked !== "all" && rec.embarked !== filters.embarked) {
      return false;
    }
    if (filters.family && filters.family !== "all" && rec.family !== filters.family) {
      return false;
    }
    if (filters.cabinStatus && filters.cabinStatus !== "all" && rec.cabin !== filters.cabinStatus) {
      return false;
    }
    if (filters.ageBand && filters.ageBand !== "all") {
      if (filters.ageBand === "Observed Only") {
        if (rec.age === null) return false;
      } else if (filters.ageBand === "Missing Age") {
        if (rec.age !== null) return false;
      } else if (filters.ageBand === "Older (>12)") {
        if (rec.age === null || rec.age <= 12) return false;
      } else if (rec.ageBand !== filters.ageBand) {
        return false;
      }
    }
    return true;
  });
}

export function summarizeCohort(rows: TrainFilterRecord[]): CohortMetrics {
  const n = rows.length;
  let survived = 0;
  let ageMissingCount = 0;
  let cabinMissingCount = 0;
  for (const r of rows) {
    if (r.survived === 1) survived += 1;
    if (r.age === null) ageMissingCount += 1;
    if (r.cabin === "Missing") cabinMissingCount += 1;
  }
  const perished = n - survived;
  const rate = n > 0 ? survived / n : Number.NaN;
  const [wilsonLow, wilsonHigh] = wilsonCI(survived, n);
  return {
    n,
    survived,
    perished,
    ageMissingCount,
    cabinMissingCount,
    rate,
    wilsonLow,
    wilsonHigh,
    smallSampleWarning: n > 0 && n < SMALL_SAMPLE_THRESHOLD,
  };
}

/**
 * Compute exact two-group comparison statistics mirroring src/eda/relationship_analysis._odds_ratio_and_risk.
 */
export function compareCohorts(
  rowsA: TrainFilterRecord[],
  rowsB: TrainFilterRecord[],
): GroupComparisonResult {
  const groupA = summarizeCohort(rowsA);
  const groupB = summarizeCohort(rowsB);

  const idsA = new Set(rowsA.map((r) => r.id));
  let overlapCount = 0;
  for (const r of rowsB) {
    if (idsA.has(r.id)) overlapCount += 1;
  }

  if (groupA.n === 0 || groupB.n === 0) {
    return {
      groupA,
      groupB,
      overlapCount,
      isValidDisjointComparison: false,
      riskDiffPp: Number.NaN,
      rdLowPp: Number.NaN,
      rdHighPp: Number.NaN,
      relativeRisk: null,
      oddsRatio: Number.NaN,
      orLow: Number.NaN,
      orHigh: Number.NaN,
      fisherP: Number.NaN,
      hasZeroCellCorrection: false,
    };
  }

  const a1Raw = groupA.survived;
  const a0Raw = groupA.perished;
  const b1Raw = groupB.survived;
  const b0Raw = groupB.perished;

  const fisherP = fisherExact2x2(a1Raw, a0Raw, b1Raw, b0Raw);
  const hasZeroCellCorrection = Math.min(a1Raw, a0Raw, b1Raw, b0Raw) === 0;
  const corr = hasZeroCellCorrection ? 0.5 : 0.0;
  const a1 = a1Raw + corr;
  const a0 = a0Raw + corr;
  const b1 = b1Raw + corr;
  const b0 = b0Raw + corr;

  const oddsRatio = (a1 / a0) / (b1 / b0);
  const seLogOr = Math.sqrt(1 / a1 + 1 / a0 + 1 / b1 + 1 / b0);
  const logOr = Math.log(oddsRatio);
  const orLow = Math.exp(logOr - 1.96 * seLogOr);
  const orHigh = Math.exp(logOr + 1.96 * seLogOr);

  const pA = a1Raw / groupA.n;
  const pB = b1Raw / groupB.n;
  const rd = pA - pB;
  const seRd = Math.sqrt((pA * (1 - pA)) / groupA.n + (pB * (1 - pB)) / groupB.n);

  return {
    groupA,
    groupB,
    overlapCount,
    isValidDisjointComparison: overlapCount === 0,
    riskDiffPp: (rd * 100),
    rdLowPp: ((rd - 1.96 * seRd) * 100),
    rdHighPp: ((rd + 1.96 * seRd) * 100),
    relativeRisk: pB > 0 ? pA / pB : null,
    oddsRatio,
    orLow,
    orHigh,
    fisherP,
    hasZeroCellCorrection,
  };
}

export function formatPValue(p: number): string {
  if (!Number.isFinite(p)) return "N/A";
  if (p < 0.0001) return p.toExponential(2);
  return p.toFixed(4);
}
