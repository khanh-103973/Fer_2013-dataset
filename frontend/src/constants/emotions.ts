export type EmotionKey =
  | "Angry"
  | "Disgust"
  | "Fear"
  | "Happy"
  | "Neutral"
  | "Sad"
  | "Surprise";

export const DEFAULT_EMOTION_ORDER: EmotionKey[] = [
  "Angry",
  "Disgust",
  "Fear",
  "Happy",
  "Neutral",
  "Sad",
  "Surprise",
];

export const EMOTION_VI_MAP: Record<string, string> = {
  angry: "Tức giận",
  disgust: "Ghê tởm",
  fear: "Sợ hãi",
  happy: "Vui vẻ",
  neutral: "Trung tính",
  sad: "Buồn",
  surprise: "Ngạc nhiên",
};

/**
 * High-contrast, lab-readable accent colors per emotion on #111C2E.
 * Amber (#F59E0B) is reserved for "Chưa chắc" and Red (#EF4444) for errors.
 */
export const EMOTION_COLOR_MAP: Record<string, string> = {
  angry: "#FB7185",     // Rose (distinct from error red)
  disgust: "#A3E635",   // Lime
  fear: "#A78BFA",      // Violet
  happy: "#2DD4BF",     // Lab teal
  neutral: "#94A3B8",   // Slate
  sad: "#38BDF8",       // Sky blue
  surprise: "#F472B6",  // Pink
};

export function getEmotionViLabel(label: string): string {
  return EMOTION_VI_MAP[label.trim().toLowerCase()] ?? label;
}

export function getEmotionColor(label: string): string {
  return EMOTION_COLOR_MAP[label.trim().toLowerCase()] ?? "#2DD4BF";
}

export type LightingConditionKey = "clean" | "dark" | "bright" | "shadow";

export const LIGHTING_CONDITION_ORDER: LightingConditionKey[] = [
  "clean",
  "dark",
  "bright",
  "shadow",
];

export const LIGHTING_CONDITION_META: Record<
  LightingConditionKey,
  {
    labelVi: string;
    shortVi: string;
    simulationNote: string;
  }
> = {
  clean: {
    labelVi: "Ảnh gốc",
    shortVi: "Gốc",
    simulationNote: "Ảnh gốc từ tập đánh giá, chưa biến đổi độ sáng tổng hợp.",
  },
  dark: {
    labelVi: "Thiếu sáng",
    shortVi: "Thiếu sáng",
    simulationNote: "Ánh sáng mô phỏng: nhân cường độ điểm ảnh với 0,45 trước tiền xử lý.",
  },
  bright: {
    labelVi: "Quá sáng",
    shortVi: "Quá sáng",
    simulationNote: "Ánh sáng mô phỏng: nhân cường độ điểm ảnh với 1,65 và cắt ngưỡng [0, 255] trước tiền xử lý.",
  },
  shadow: {
    labelVi: "Bóng đổ",
    shortVi: "Bóng đổ",
    simulationNote: "Ánh sáng mô phỏng: nhân nửa trái khuôn mặt với 0,35 trước tiền xử lý.",
  },
};
