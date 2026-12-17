export type RuntimeMode = "cloud" | "local";

export interface HealthState {
  mode: RuntimeMode;
  ready: boolean;
  loading: boolean;
  status_msg: string;
  progress: {
    loaded: number;
    total: number;
  };
  device: string;
  models_loaded: string[];
  missing_models: string[];
  error: string | null;
  model_version: string;
  calibration_hash: string;
}

export interface SampleItem {
  id: string;
  label: string;
  dataset: string;
  true_grade: number | null;
  true_quality: string;
}

export interface SamplesResponse {
  ready: boolean;
  status_msg: string;
  device: string;
  models_loaded: string[];
  model_version: string;
  samples: SampleItem[];
}

export interface PredictionDecision {
  image_uid: string;
  status: "graded" | "abstain" | "ungradable";
  ungradable_reason: string | null;
  quality?: {
    good: number;
    usable: number;
    reject: number;
  };
  grade?: number;
  grade_flagged?: boolean;
  grade_probs?: number[];
  p_referable?: number;
  referable?: boolean;
  p_vtdr?: number;
  vtdr?: boolean;
  uncertainty?: {
    sigma_s: number;
    conformal_set: number[];
    ood_score: number;
  };
  triage: "rescreen_12m" | "refer" | "urgent_refer" | "human_grader" | "recapture";
  model_version: string;
  calibration_hash?: string;
}

export interface PerModelEntry {
  score: number;
  grade: number;
  p_referable: number;
  grade_probs: number[];
}

export interface PredictResponse {
  decision: PredictionDecision;
  abstain_reasons?: string[];
  continuous_score?: number;
  per_model: Record<string, PerModelEntry>;
  visuals: {
    raw_b64?: string;
    fov_b64?: string;
    graham_b64?: string;
    gradcam_b64?: string;
  };
  meta: {
    device: string;
    latency_ms: number;
    tta_views?: number;
    truth?: {
      label: string;
      true_grade: number | null;
      true_quality: string;
    } | null;
  };
}
