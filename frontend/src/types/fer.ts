import type { LightingConditionKey } from "../constants/emotions";

export type ModelArch = "cnn" | "resnet50";

export type DataSourceOrigin =
  | "connected_model"
  | "experiment_report"
  | "demo_fixture";

export type DemoLifecycleStatus =
  | "camera_off"
  | "requesting_permission"
  | "permission_denied"
  | "camera_not_found"
  | "loading_model"
  | "detecting"
  | "no_face_detected"
  | "uncertain"
  | "video_unreadable"
  | "invalid_image"
  | "missing_checkpoint"
  | "service_disconnected";

export interface ModelCheckpointStatus {
  arch: ModelArch;
  label: string;
  available: boolean;
  weightsPath: string | null;
  initialization: "random" | "legacy/unspecified" | "untrained" | string;
  sha256: string | null;
  preprocessing: {
    img_size: number;
    mode?: string | null;
    clahe: boolean;
    gamma: boolean;
    grayscale: boolean;
  };
  note?: string;
}

export interface InferenceCapabilities {
  connected: boolean;
  serviceVersion?: string;
  device?: string;
  models: Record<ModelArch, ModelCheckpointStatus>;
  supportsTta: boolean;
  supportsThreshold: boolean;
  supportsSmoothing: boolean;
  supportsMinConfidence: boolean;
  defaultEmotionThreshold: number;
  defaultSmoothingAlpha: number;
  defaultMinConfidence: number;
}

export interface FacePrediction {
  id: number;
  /** [x1, y1, x2, y2] in original frame pixel coordinates */
  box: [number, number, number, number];
  /** Softmax scores matching `labels` order */
  probabilities: number[];
  topLabel: string;
  topScore: number;
  uncertain: boolean;
}

export interface InferenceFrameResult {
  origin: "connected_model" | "demo_fixture";
  model: ModelArch;
  checkpointAvailable: boolean;
  checkpointOrigin: string;
  frameWidth: number;
  frameHeight: number;
  labels: string[];
  faces: FacePrediction[];
  latencyMs: number | null;
  fps: number | null;
}

export interface PerClassMetric {
  precision: number | null;
  recall: number | null;
  "f1-score": number | null;
  support: number | null;
}

export interface ConditionMetrics {
  samples: number | null;
  accuracy: number | null;
  macro_f1: number | null;
  per_class: Record<string, PerClassMetric>;
  confusion_matrix: number[][];
  description?: string;
}

export interface TrainingHistoryEpoch {
  epoch: number;
  train_loss: number;
  train_accuracy: number;
  val_loss: number;
  val_accuracy: number;
  val_macro_f1: number;
  seconds?: number;
}

export interface ExperimentReport {
  id: string;
  title: string;
  origin: "experiment_report" | "demo_fixture";
  checkpoint: string;
  checkpoint_sha256: string | null;
  model: ModelArch | string;
  initialization: string;
  split: "val" | "test" | string;
  sampled_smoke_test: boolean;
  labels: string[];
  preprocessing: {
    img_size: number | null;
    mode?: string | null;
    clahe: boolean | null;
    gamma: boolean | null;
  };
  horizontal_flip_tta: boolean | null;
  conditions: Partial<Record<LightingConditionKey, ConditionMetrics>>;
  historySnapshot?: TrainingHistoryEpoch[] | null;
  learningCurvesUrl?: string | null;
  sourcePath?: string;
}

export interface ComparisonBasisResult {
  comparable: boolean;
  mode: "single" | "architecture_or_training" | "inference_ablation" | "not_comparable";
  reasonVi: string;
}
