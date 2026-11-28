import { afterEach, describe, expect, it, vi } from "vitest";
import { computeContainedRect } from "../components/demo/FaceOverlayCanvas";
import {
  DISCONNECTED_CAPABILITIES,
  fetchInferenceHealth,
  predictSingleFrame,
} from "./inferenceAdapter";
import {
  loadStaticReports,
  normalizeMetricsJson,
  parsePerClassCsv,
  parseUploadedReportFiles,
} from "./reportAdapter";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("API and network edge cases", () => {
  it("falls back to DISCONNECTED_CAPABILITIES on network failure, HTTP 500, or invalid JSON", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});

    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new TypeError("Failed to fetch"));
    expect(await fetchInferenceHealth(undefined, "http://127.0.0.1:8000")).toEqual(
      DISCONNECTED_CAPABILITIES
    );

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("boom", { status: 500 }));
    expect(await fetchInferenceHealth(undefined, "http://127.0.0.1:8000")).toEqual(
      DISCONNECTED_CAPABILITIES
    );

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response("not-json", { status: 200, headers: { "Content-Type": "application/json" } })
    );
    expect(await fetchInferenceHealth(undefined, "http://127.0.0.1:8000")).toEqual(
      DISCONNECTED_CAPABILITIES
    );
  });

  it("maps HTTP 404, 413, 422, 500 and handles empty faces response cleanly", async () => {
    const baseParams = {
      imageDataUrl: "data:image/jpeg;base64,abc",
      model: "cnn" as const,
      tta: false,
      emotionThreshold: 0.45,
      smoothingAlpha: 0.4,
      minConfidence: 0.6,
      sourceSessionId: "edge-test",
      baseUrlOverride: "http://127.0.0.1:8000",
    };

    const errorCases: Array<[number, string, string]> = [
      [404, JSON.stringify({ error: "MISSING_CHECKPOINT" }), "MISSING_CHECKPOINT"],
      [413, JSON.stringify({ error: "PAYLOAD_TOO_LARGE" }), "PAYLOAD_TOO_LARGE"],
      [422, JSON.stringify({ error: "INVALID_IMAGE" }), "INVALID_IMAGE"],
      [500, "internal error", "HTTP_500"],
    ];

    for (const [status, body, expected] of errorCases) {
      vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response(body, { status }));
      const controller = new AbortController();
      await expect(predictSingleFrame(baseParams, controller.signal)).rejects.toThrow(expected);
    }

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ model: "cnn", faces: [], frame_width: 640, frame_height: 480 }), {
        status: 200,
      })
    );
    const emptyResult = await predictSingleFrame(baseParams, new AbortController().signal);
    expect(emptyResult.faces).toEqual([]);
    expect(emptyResult.labels).toHaveLength(7);
  });
});

describe("Report parsing and geometry edge cases", () => {
  it("handles empty, header-only, and malformed CSV inputs without NaN", () => {
    expect(parsePerClassCsv("")).toEqual({});
    expect(parsePerClassCsv("condition,class,precision,recall,f1,support")).toEqual({});
    expect(parsePerClassCsv("wrong,headers\n1,2")).toEqual({});

    const parsed = parsePerClassCsv(
      "condition,class,precision,recall,f1,support\nclean,Happy,NaN,Infinity,0.8,notanumber"
    );
    expect(parsed.clean?.Happy?.precision).toBeNull();
    expect(parsed.clean?.Happy?.recall).toBeNull();
    expect(parsed.clean?.Happy?.["f1-score"]).toBeCloseTo(0.8);
    expect(parsed.clean?.Happy?.support).toBeNull();
  });

  it("normalizes completely empty metrics JSON safely", () => {
    const normalized = normalizeMetricsJson({}, { id: "empty_run" });
    expect(normalized.id).toBe("empty_run");
    expect(normalized.labels).toHaveLength(7);
    expect(normalized.conditions).toEqual({});
    expect(normalized.checkpoint_sha256).toBeNull();
    expect(normalized.preprocessing.img_size).toBeNull();
  });

  it("returns empty array when static manifest is missing or network fails", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("", { status: 404 }));
    expect(await loadStaticReports()).toEqual([]);

    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("offline"));
    expect(await loadStaticReports()).toEqual([]);
  });

  it("skips corrupt uploaded JSON while still parsing valid report files", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    expect(await parseUploadedReportFiles([])).toEqual([]);

    const badFile = new File(["{corrupt"], "bad.json", { type: "application/json" });
    const goodFile = new File(
      [
        JSON.stringify({
          model: "cnn",
          initialization: "random",
          split: "test",
          conditions: { clean: { samples: 10, accuracy: 0.7, macro_f1: 0.65, per_class: {}, confusion_matrix: [] } },
        }),
      ],
      "good_run.json",
      { type: "application/json" }
    );

    const parsed = await parseUploadedReportFiles([badFile, goodFile]);
    expect(parsed).toHaveLength(1);
    expect(parsed[0].id).toBe("good_run");
    expect(parsed[0].conditions.clean?.accuracy).toBeCloseTo(0.7);
  });

  it("handles zero and negative dimensions in computeContainedRect without NaN", () => {
    const cases: Array<[number, number, number, number]> = [
      [0, 0, 640, 480],
      [960, 540, 0, 0],
      [-10, 540, 640, -5],
    ];
    for (const [cw, ch, sw, sh] of cases) {
      const rect = computeContainedRect(cw, ch, sw, sh);
      expect(Number.isFinite(rect.offsetX)).toBe(true);
      expect(Number.isFinite(rect.offsetY)).toBe(true);
      expect(Number.isFinite(rect.width)).toBe(true);
      expect(Number.isFinite(rect.height)).toBe(true);
    }
  });
});
