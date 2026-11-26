import { describe, expect, it } from "vitest";
import {
  DISCONNECTED_CAPABILITIES,
  fetchInferenceHealth,
  formatPredictionHeadline,
  predictSingleFrame,
} from "./inferenceAdapter";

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
});
