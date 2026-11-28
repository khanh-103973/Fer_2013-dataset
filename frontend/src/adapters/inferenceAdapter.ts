import { DEFAULT_EMOTION_ORDER, getEmotionViLabel } from "../constants/emotions";
import type {
  FacePrediction,
  InferenceCapabilities,
  InferenceFrameResult,
  ModelArch,
} from "../types/fer";
import { isAbortError } from "../utils/demoMedia";

export function getApiBaseUrl(): string {
  const raw = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return (raw ?? "").trim().replace(/\/+$/, "");
}

export function formatPreprocessModeLabel(
  mode: string | null | undefined,
  clahe: boolean | null | undefined
): string {
  switch (mode) {
    case "lab_clahe":
      return "LAB CLAHE (kênh L)";
    case "hsv_hist":
      return "HSV Histogram (kênh V)";
    case "hsv_clahe":
      return "HSV CLAHE (kênh V)";
    case "rgb_hist":
      return "RGB Histogram";
    case "rgb":
      return "RGB gốc";
    default:
      if (clahe === true) return "LAB CLAHE (kênh L)";
      if (clahe === false) return "RGB gốc";
      return "—";
  }
}

export const DISCONNECTED_CAPABILITIES: InferenceCapabilities = {
  connected: false,
  models: {
    cnn: {
      arch: "cnn",
      label: "CNN tự thiết kế",
      available: false,
      weightsPath: "weights/cnn_clahe_only_30ep/best_emotion_model.pth",
      initialization: "random",
      sha256: null,
      preprocessing: {
        img_size: 224,
        mode: "lab_clahe",
        clahe: true,
        gamma: false,
        grayscale: true,
      },
      note: "Chưa kết nối dịch vụ suy luận để kiểm tra checkpoint.",
    },
    resnet50: {
      arch: "resnet50",
      label: "ResNet-50",
      available: false,
      weightsPath: "weights/resnet50_scratch/best_emotion_model.pth",
      initialization: "random",
      sha256: null,
      preprocessing: {
        img_size: 224,
        mode: "lab_clahe",
        clahe: true,
        gamma: false,
        grayscale: true,
      },
      note: "Chưa kết nối dịch vụ suy luận để kiểm tra checkpoint.",
    },
  },
  supportsTta: false,
  supportsThreshold: false,
  supportsSmoothing: false,
  supportsMinConfidence: false,
  defaultEmotionThreshold: 0.45,
  defaultSmoothingAlpha: 0.4,
  defaultMinConfidence: 0.6,
};

export async function fetchInferenceHealth(
  signal?: AbortSignal,
  baseUrlOverride?: string
): Promise<InferenceCapabilities> {
  const baseUrl = (baseUrlOverride ?? getApiBaseUrl()).replace(/\/+$/, "");
  if (!baseUrl) {
    return DISCONNECTED_CAPABILITIES;
  }

  try {
    const res = await fetch(`${baseUrl}/api/health`, {
      method: "GET",
      signal,
      cache: "no-store",
    });
    if (!res.ok) return DISCONNECTED_CAPABILITIES;
    const data = (await res.json()) as Record<string, unknown>;
    const rawModels = (data.models as Record<string, Record<string, unknown>>) ?? {};

    const parseModel = (arch: ModelArch, defaultLabel: string) => {
      const m = rawModels[arch] ?? {};
      const pre = (m.preprocessing as Record<string, unknown>) ?? {};
      return {
        arch,
        label: typeof m.label === "string" ? m.label : defaultLabel,
        available: Boolean(m.available),
        weightsPath: typeof m.weights_path === "string" ? m.weights_path : null,
        initialization:
          typeof m.initialization === "string" ? m.initialization : "random",
        sha256: typeof m.sha256 === "string" ? m.sha256 : null,
        preprocessing: {
          img_size: typeof pre.img_size === "number" ? pre.img_size : 224,
          mode:
            typeof pre.mode === "string"
              ? pre.mode
              : typeof pre.clahe === "boolean"
                ? pre.clahe
                  ? "lab_clahe"
                  : "rgb"
                : null,
          clahe: typeof pre.clahe === "boolean" ? pre.clahe : true,
          gamma: typeof pre.gamma === "boolean" ? pre.gamma : false,
          grayscale: typeof pre.grayscale === "boolean" ? pre.grayscale : true,
        },
        note: typeof m.note === "string" ? m.note : undefined,
      };
    };

    return {
      connected: true,
      serviceVersion: typeof data.version === "string" ? data.version : undefined,
      device: typeof data.device === "string" ? data.device : undefined,
      models: {
        cnn: parseModel("cnn", "CNN tự thiết kế"),
        resnet50: parseModel("resnet50", "ResNet-50"),
      },
      supportsTta: Boolean(data.supports_tta ?? true),
      supportsThreshold: Boolean(data.supports_threshold ?? true),
      supportsSmoothing: Boolean(data.supports_smoothing ?? true),
      supportsMinConfidence: Boolean(data.supports_min_confidence ?? true),
      defaultEmotionThreshold:
        typeof data.default_emotion_threshold === "number"
          ? data.default_emotion_threshold
          : 0.45,
      defaultSmoothingAlpha:
        typeof data.default_smoothing_alpha === "number"
          ? data.default_smoothing_alpha
          : 0.4,
      defaultMinConfidence:
        typeof data.default_min_confidence === "number"
          ? data.default_min_confidence
          : 0.6,
    };
  } catch (err) {
    if (!isAbortError(err)) {
      console.warn("[inferenceAdapter] Health check failed:", err);
    }
    return DISCONNECTED_CAPABILITIES;
  }
}

export interface PredictFrameParams {
  imageDataUrl: string;
  model: ModelArch;
  tta: boolean;
  emotionThreshold: number;
  smoothingAlpha: number;
  minConfidence: number;
  sourceSessionId: string;
  fullRangeFallback?: boolean;
  baseUrlOverride?: string;
}

export async function predictSingleFrame(
  params: PredictFrameParams,
  signal: AbortSignal
): Promise<InferenceFrameResult> {
  const baseUrl = (params.baseUrlOverride ?? getApiBaseUrl()).replace(/\/+$/, "");
  if (!baseUrl) {
    throw new Error("API_NOT_CONFIGURED");
  }

  const res = await fetch(`${baseUrl}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      image_base64: params.imageDataUrl,
      model: params.model,
      tta: params.tta,
      emotion_threshold: params.emotionThreshold,
      smoothing_alpha: params.smoothingAlpha,
      min_confidence: params.minConfidence,
      session_id: params.sourceSessionId,
      full_range_fallback: Boolean(params.fullRangeFallback),
    }),
  });

  if (res.status === 404 || res.status === 413 || res.status === 422) {
    const errBody = (await res.json().catch(() => ({}))) as { error?: string };
    if (errBody.error === "MISSING_CHECKPOINT") {
      throw new Error("MISSING_CHECKPOINT");
    }
    if (res.status === 413 || errBody.error === "PAYLOAD_TOO_LARGE") {
      throw new Error("PAYLOAD_TOO_LARGE");
    }
    throw new Error(errBody.error || `HTTP_${res.status}`);
  }
  if (!res.ok) {
    throw new Error(`HTTP_${res.status}`);
  }

  const data = (await res.json()) as Record<string, unknown>;
  const labels = Array.isArray(data.labels)
    ? data.labels.filter((l): l is string => typeof l === "string")
    : [...DEFAULT_EMOTION_ORDER];

  const rawFaces = Array.isArray(data.faces) ? data.faces : [];
  const faces: FacePrediction[] = rawFaces.map((f, index) => {
    const face = f as Record<string, unknown>;
    const boxArr = Array.isArray(face.box) ? face.box.map(Number) : [0, 0, 0, 0];
    const probs = Array.isArray(face.probabilities)
      ? face.probabilities.map(Number)
      : labels.map(() => 0);

    let maxIdx = 0;
    for (let i = 1; i < probs.length; i += 1) {
      if (probs[i] > probs[maxIdx]) maxIdx = i;
    }
    const topLabel =
      typeof face.top_label === "string"
        ? face.top_label
        : labels[maxIdx] ?? "Neutral";
    const topScore =
      typeof face.top_score === "number" ? face.top_score : probs[maxIdx] ?? 0;

    return {
      id: typeof face.id === "number" ? face.id : index + 1,
      box: [boxArr[0] ?? 0, boxArr[1] ?? 0, boxArr[2] ?? 0, boxArr[3] ?? 0],
      probabilities: probs,
      topLabel,
      topScore,
      uncertain:
        typeof face.uncertain === "boolean"
          ? face.uncertain
          : topScore < params.emotionThreshold,
    };
  });

  return {
    origin: "connected_model",
    model: (data.model as ModelArch) ?? params.model,
    checkpointAvailable: Boolean(data.checkpoint_available ?? true),
    checkpointOrigin:
      typeof data.checkpoint_origin === "string"
        ? data.checkpoint_origin
        : "random",
    frameWidth: Number(data.frame_width ?? 640),
    frameHeight: Number(data.frame_height ?? 360),
    labels,
    faces,
    latencyMs: typeof data.latency_ms === "number" ? data.latency_ms : null,
    fps: typeof data.fps === "number" ? data.fps : null,
  };
}

export function formatPredictionHeadline(face: FacePrediction): string {
  if (face.uncertain) {
    return "Chưa chắc";
  }
  return getEmotionViLabel(face.topLabel);
}
