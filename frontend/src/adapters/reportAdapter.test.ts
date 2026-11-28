import { describe, expect, it } from "vitest";
import { computeContainedRect } from "../components/demo/FaceOverlayCanvas";
import { getEmotionViLabel } from "../constants/emotions";
import { DEMO_EXPERIMENT_REPORTS } from "../data/demoFixtures";
import {
  evaluateComparisonBasis,
  normalizeMetricsJson,
  parsePerClassCsv,
} from "./reportAdapter";

describe("emotions mapping", () => {
  it("maps all 7 English emotion keys to Vietnamese labels", () => {
    expect(getEmotionViLabel("Angry")).toBe("Tức giận");
    expect(getEmotionViLabel("Disgust")).toBe("Ghê tởm");
    expect(getEmotionViLabel("Fear")).toBe("Sợ hãi");
    expect(getEmotionViLabel("Happy")).toBe("Vui vẻ");
    expect(getEmotionViLabel("Neutral")).toBe("Trung tính");
    expect(getEmotionViLabel("Sad")).toBe("Buồn");
    expect(getEmotionViLabel("Surprise")).toBe("Ngạc nhiên");
  });
});

describe("reportAdapter", () => {
  it("normalizes metrics.json and preserves label ordering", () => {
    const raw = {
      checkpoint: "weights/cnn_scratch/best_emotion_model.pth",
      checkpoint_sha256: "abc123",
      model: "cnn",
      initialization: "random",
      split: "test",
      sampled_smoke_test: true,
      labels: ["Happy", "Angry", "Neutral", "Sad", "Fear", "Disgust", "Surprise"],
      preprocessing: { img_size: 224, clahe: true, gamma: false },
      horizontal_flip_tta: true,
      conditions: {
        clean: {
          samples: 14,
          accuracy: 0.5,
          macro_f1: 0.45,
          per_class: {
            Happy: { precision: 0.8, recall: 0.5, "f1-score": 0.61, support: 2 },
          },
          confusion_matrix: [[1, 0], [0, 1]],
        },
      },
    };

    const report = normalizeMetricsJson(raw, { id: "smoke_run" });
    expect(report.labels[0]).toBe("Happy");
    expect(report.sampled_smoke_test).toBe(true);
    expect(report.conditions.clean?.samples).toBe(14);
    expect(report.conditions.clean?.per_class.Happy?.["f1-score"]).toBe(0.61);
    expect(report.conditions.clean?.per_class.Angry?.precision).toBeNull();
  });

  it("parses per_class.csv as fallback metrics", () => {
    const csv = [
      "condition,class,precision,recall,f1,support",
      "dark,Angry,0.52,0.48,0.50,491",
      "dark,Happy,0.75,0.80,0.77,895",
    ].join("\n");
    const parsed = parsePerClassCsv(csv);
    expect(parsed.dark?.Angry?.precision).toBeCloseTo(0.52);
    expect(parsed.dark?.Happy?.support).toBe(895);
  });

  it("validates comparison basis rules accurately", () => {
    const [resnetTest, cnnTest, baselineTest, resnetValTta] =
      DEMO_EXPERIMENT_REPORTS;

    // Cross-architecture on same test split & same scratch initialization
    const validArch = evaluateComparisonBasis(resnetTest, cnnTest);
    expect(validArch.comparable).toBe(true);
    expect(validArch.mode).toBe("architecture_or_training");

    // Same architecture + training recipe vs baseline (no CLAHE) -> valid
    const validRecipe = evaluateComparisonBasis(cnnTest, baselineTest);
    expect(validRecipe.comparable).toBe(true);

    // Different splits (test vs val) -> not comparable
    const diffSplit = evaluateComparisonBasis(resnetTest, resnetValTta);
    expect(diffSplit.comparable).toBe(false);
    expect(diffSplit.reasonVi).toContain("Chưa đủ thông tin để đối chiếu trực tiếp");

    // Mixing legacy initialization with random -> not comparable
    const legacyRun = { ...cnnTest, id: "legacy", initialization: "legacy/unspecified" };
    const legacyCheck = evaluateComparisonBasis(resnetTest, legacyRun);
    expect(legacyCheck.comparable).toBe(false);
    expect(legacyCheck.reasonVi).toContain("Chưa đủ thông tin để đối chiếu trực tiếp");

    // Inference-only ablation (TTA differs with same model/preprocessing) requires matching SHA-256
    const ttaDifferentSha = {
      ...resnetTest,
      id: "resnet_tta_other_ckpt",
      checkpoint_sha256: "different-sha",
      horizontal_flip_tta: true,
    };
    const invalidTta = evaluateComparisonBasis(resnetTest, ttaDifferentSha);
    expect(invalidTta.comparable).toBe(false);

    const ttaSameSha = {
      ...resnetTest,
      id: "resnet_tta_same_ckpt",
      horizontal_flip_tta: true,
    };
    const validTta = evaluateComparisonBasis(resnetTest, ttaSameSha);
    expect(validTta.comparable).toBe(true);
    expect(validTta.mode).toBe("inference_ablation");

    // Different preprocessing modes (rgb vs hsv_hist) with both clahe=false are distinct recipes
    const hsvHistReport = normalizeMetricsJson(
      {
        checkpoint: "weights/cnn_hsv_hist_30ep/best_emotion_model.pth",
        checkpoint_sha256: "hsv-sha",
        model: "cnn",
        initialization: "random",
        split: "test",
        preprocessing: { img_size: 224, mode: "hsv_hist", clahe: false, gamma: false },
        horizontal_flip_tta: true,
        conditions: { clean: { samples: 70, accuracy: 0.6, macro_f1: 0.56, per_class: {}, confusion_matrix: [] } },
      },
      { id: "test_cnn_hsv_hist", origin: "demo_fixture" }
    );
    expect(hsvHistReport.preprocessing.mode).toBe("hsv_hist");
    const baselineVsHsv = evaluateComparisonBasis(baselineTest, hsvHistReport);
    expect(baselineVsHsv.comparable).toBe(true);
    expect(baselineVsHsv.mode).toBe("architecture_or_training");
  });
});

describe("FaceOverlayCanvas coordinate mapping", () => {
  it("computes pillarboxed contained rect for 4:3 webcam inside 16:9 viewport", () => {
    const rect = computeContainedRect(960, 540, 640, 480);
    expect(rect.height).toBe(540);
    expect(rect.width).toBe(720);
    expect(rect.offsetX).toBe(120);
    expect(rect.offsetY).toBe(0);
  });
});
