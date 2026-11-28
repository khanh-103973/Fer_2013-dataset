import { describe, expect, it } from "vitest";
import {
  DISCONNECTED_CAPABILITIES,
  fetchInferenceHealth,
  formatPredictionHeadline,
  formatPreprocessModeLabel,
  predictSingleFrame,
} from "./inferenceAdapter";
import { mapInferenceError } from "../utils/demoMedia";
import { formatDeltaPoints, formatInteger, formatPercent, formatSeconds } from "../utils/formatters";

describe("inferenceAdapter", () => {
  it("returns disconnected capabilities when API base URL is empty", async () => {
    const cap = await fetchInferenceHealth(undefined, "");
    expect(cap.connected).toBe(false);
    expect(cap).toEqual(DISCONNECTED_CAPABILITIES);
  });

  it("throws API_NOT_CONFIGURED when predicting without base URL", async () => {
    const controller = new AbortController();
    await expect(
      predictSingleFrame(
        {
          imageDataUrl: "data:image/jpeg;base64,abc",
          model: "resnet50",
          tta: false,
          emotionThreshold: 0.45,
          smoothingAlpha: 0.4,
          minConfidence: 0.6,
          sourceSessionId: "test",
          baseUrlOverride: "",
        },
        controller.signal
      )
    ).rejects.toThrow("API_NOT_CONFIGURED");
  });

  it("formats uncertain vs confident face prediction headlines", () => {
    expect(
      formatPredictionHeadline({
        id: 1,
        box: [0, 0, 50, 50],
        probabilities: [0.1, 0.1, 0.1, 0.34, 0.2, 0.1, 0.06],
        topLabel: "Happy",
        topScore: 0.34,
        uncertain: true,
      })
    ).toBe("Chưa chắc");

    expect(
      formatPredictionHeadline({
        id: 1,
        box: [0, 0, 50, 50],
        probabilities: [0.02, 0.01, 0.02, 0.82, 0.08, 0.02, 0.03],
        topLabel: "Happy",
        topScore: 0.82,
        uncertain: false,
      })
    ).toBe("Vui vẻ");
  });

  it("formats preprocessing modes, numeric formatters, and API error mappings", () => {
    expect(formatPreprocessModeLabel("hsv_hist", false)).toBe("HSV Histogram (kênh V)");
    expect(formatPreprocessModeLabel("lab_clahe", true)).toBe("LAB CLAHE (kênh L)");
    expect(formatPreprocessModeLabel(undefined, false)).toBe("RGB gốc");

    expect(formatPercent(0.5812)).toBe("58.12%");
    expect(formatPercent(null)).toBe("—");
    expect(formatInteger(3589)).toBe("3.589");
    expect(formatSeconds(125)).toBe("02:05");
    expect(formatDeltaPoints(0.5, 0.55)).toEqual({ text: "B - A: +5.00 đ%", positive: true });

    expect(mapInferenceError(new Error("PAYLOAD_TOO_LARGE"), false, "image").status).toBe("invalid_image");
    expect(mapInferenceError(new Error("MISSING_CHECKPOINT"), false, "live").status).toBe("missing_checkpoint");
    expect(mapInferenceError(new Error("network"), true, "live").message).toContain("20 giây");
  });
});
