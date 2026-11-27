import { DEFAULT_EMOTION_ORDER, LIGHTING_CONDITION_ORDER } from "../constants/emotions";
import type {
  ConditionMetrics, ExperimentReport, FacePrediction, InferenceCapabilities,
  InferenceFrameResult, ModelArch, ModelCheckpointStatus,
} from "../types/fer";

export type DemoPresetScene = "confident_happy" | "uncertain_low_light" | "multi_face" | "no_face";

function demoModel(arch: ModelArch): ModelCheckpointStatus {
  return {
    arch, label: arch === "cnn" ? "CNN" : "ResNet-50", available: true,
    weightsPath: null, initialization: "demo_fixture", sha256: null,
    preprocessing: { img_size: 224, clahe: true, gamma: false, grayscale: true },
    note: "Mô hình minh họa",
  };
}

export const DEMO_INFERENCE_CAPABILITIES: InferenceCapabilities = {
  connected: false, models: { cnn: demoModel("cnn"), resnet50: demoModel("resnet50") },
  supportsTta: false, supportsThreshold: true, supportsSmoothing: false, supportsMinConfidence: false,
  defaultEmotionThreshold: 0.45, defaultSmoothingAlpha: 0.4, defaultMinConfidence: 0.6,
};

export function buildDemoInferenceResult(
  scene: DemoPresetScene, model: ModelArch, threshold: number,
): InferenceFrameResult {
  const faces: FacePrediction[] = [];
  function addFace(box: FacePrediction["box"], probabilities: number[]) {
    const topScore = Math.max(...probabilities);
    faces.push({
      id: faces.length + 1, box, probabilities, topScore,
      topLabel: DEFAULT_EMOTION_ORDER[probabilities.indexOf(topScore)], uncertain: topScore < threshold,
    });
  }
  const happy = [0.02, 0.01, 0.03, 0.82, 0.07, 0.03, 0.02];
  if (scene === "multi_face") {
    addFace([203, 138, 387, 366], happy);
    addFace([558, 152, 738, 376], [0.02, 0.01, 0.09, 0.03, 0.04, 0.03, 0.78]);
  } else if (scene !== "no_face") {
    addFace([372, 123, 588, 387], scene === "uncertain_low_light"
      ? [0.11, 0.05, 0.17, 0.09, 0.31, 0.2, 0.07] : happy);
  }
  return {
    origin: "demo_fixture", model, checkpointAvailable: false, checkpointOrigin: "demo_fixture",
    frameWidth: 960, frameHeight: 540, labels: DEFAULT_EMOTION_ORDER, faces, latencyMs: null, fps: null,
  };
}

// Balanced toy labels with cyclic mistakes give internally consistent demo metrics.
function exampleMetrics(correct: number): ConditionMetrics {
  const labels = DEFAULT_EMOTION_ORDER;
  const support = 10;
  const score = correct / support;
  const confusion_matrix = labels.map((_, i) => {
    const row = Array<number>(labels.length).fill(0);
    row[i] = correct;
    row[(i + 1) % labels.length] = support - correct;
    return row;
  });
  return {
    samples: labels.length * support, accuracy: score, macro_f1: score, confusion_matrix,
    per_class: Object.fromEntries(labels.map(label => [
      label, { precision: score, recall: score, "f1-score": score, support },
    ])),
  };
}

function exampleReport(model: ModelArch, clahe: boolean, tta: boolean, scores: number[]): ExperimentReport {
  const split = tta ? "val" : "test";
  const recipe = model + (clahe ? "-clahe" : "-baseline");
  return {
    id: "demo-" + recipe + "-" + split, title: "Minh họa · " + recipe + " · " + split,
    origin: "demo_fixture", checkpoint: "demo/" + recipe, checkpoint_sha256: "demo-" + recipe,
    model, initialization: "random", split, sampled_smoke_test: false, labels: DEFAULT_EMOTION_ORDER,
    preprocessing: { img_size: 224, clahe, gamma: false }, horizontal_flip_tta: tta,
    conditions: Object.fromEntries(LIGHTING_CONDITION_ORDER.map((key, i) => [key, exampleMetrics(scores[i])])),
  };
}

export const DEMO_EXPERIMENT_REPORTS: ExperimentReport[] = [
  exampleReport("resnet50", true, false, [7, 6, 5, 6]),
  exampleReport("cnn", true, false, [6, 5, 4, 5]),
  exampleReport("cnn", false, false, [6, 4, 5, 4]),
  exampleReport("resnet50", true, true, [7, 6, 6, 6]),
];
