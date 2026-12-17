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
    qwk: "0.883 (0.873–0.892)",
    auroc: "0.972 (0.968–0.976)",
    sens: "72.9%",
    spec: "98.4%",
    ece: "0.031",
    pdrAutoClear: "3 / 445",
  },
  {
    cohort: "Messidor-2",
    setting: "External Clinical Cohort",
    n: 1726,
    qwk: "0.871 (0.853–0.887)",
    auroc: "0.985 (0.980–0.989)",
    sens: "84.4%",
    spec: "97.9%",
    ece: "0.043",
    pdrAutoClear: "0 / 35",
  },
  {
    cohort: "IDRiD",
    setting: "External Clinical Cohort",
    n: 508,
    qwk: "0.820 (0.788–0.849)",
    auroc: "0.976 (0.964–0.985)",
    sens: "88.1%",
    spec: "96.3%",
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
    value: "3.18× enrichment",
    detail: "Grad-CAM attention inside lesion masks + 6.04× causal occlusion drop (n = 203)",
  },
  {
    label: "Severe Blur Stress Test (σ = 8.0, n = 500)",
    value: "100% rejected",
    detail: "0.0% silent referable DR misses under synthetic cataract blur",
  },
];
