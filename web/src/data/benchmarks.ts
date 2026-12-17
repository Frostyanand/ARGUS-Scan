export interface CohortBenchmark {
  cohort: string;
  setting: string;
  n: number;
  qwk: string;
  auroc: string;
  sens: string;
  spec: string;
  ece: string;
  pdrAutoClear: string;
}

export const COHORT_BENCHMARKS: CohortBenchmark[] = [
  {
    cohort: "Internal Multi-Center Test",
    setting: "EyePACS, DDR, APTOS, DeepDRiD",
    n: 8899,
    qwk: "0.869 (0.859–0.878)",
    auroc: "0.968 (0.964–0.972)",
    sens: "70.7%",
    spec: "98.4%",
    ece: "0.028",
    pdrAutoClear: "1 / 445",
  },
  {
    cohort: "Messidor-2",
    setting: "External Clinical Cohort",
    n: 1726,
    qwk: "0.860 (0.839–0.879)",
    auroc: "0.983 (0.977–0.988)",
    sens: "85.9%",
    spec: "96.7%",
    ece: "0.060",
    pdrAutoClear: "0 / 35",
  },
  {
    cohort: "IDRiD",
    setting: "External Clinical Cohort",
    n: 508,
    qwk: "0.812 (0.779–0.844)",
    auroc: "0.969 (0.956–0.981)",
    sens: "84.7%",
    spec: "97.9%",
    ece: "0.044",
    pdrAutoClear: "0 / 62",
  },
];

export const SAFETY_AUDITS = [
  {
    label: "Unseen Image Quality Gate (EyeQ, n = 6,957)",
    value: "91.4% accuracy",
    detail: "87.8% reject recall on ungradable captures",
  },
  {
    label: "Lesion Localization Audit (DDR, n = 222)",
    value: "3.20× enrichment",
    detail: "Grad-CAM energy concentrated inside ground-truth lesion masks",
  },
  {
    label: "Severe Blur Stress Test (σ = 8.0, n = 500)",
    value: "100% rejected",
    detail: "0.0% silent referable DR misses under synthetic cataract blur",
  },
];
