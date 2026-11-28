import {
  DEFAULT_EMOTION_ORDER,
  LIGHTING_CONDITION_ORDER,
  type LightingConditionKey,
} from "../constants/emotions";
import type {
  ComparisonBasisResult,
  ConditionMetrics,
  ExperimentReport,
  PerClassMetric,
  TrainingHistoryEpoch,
} from "../types/fer";
import { isAbortError } from "../utils/demoMedia";

export interface ReportManifestEntry {
  id: string;
  title?: string;
  metricsPath: string;
  perClassCsvPath?: string;
  historySnapshotPath?: string;
  learningCurvesPath?: string;
}

export interface ReportManifest {
  generatedAt?: string;
  reports: ReportManifestEntry[];
}

function toFiniteNumberOrNull(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

/**
 * Parse `per_class.csv` exported by `src/evaluate.py` as fallback when
 * `per_class` in `metrics.json` is incomplete or missing.
 */
export function parsePerClassCsv(
  csvText: string
): Partial<Record<LightingConditionKey, Record<string, PerClassMetric>>> {
  const lines = csvText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (lines.length < 2) return {};

  const headers = lines[0].split(",").map((h) => h.trim().toLowerCase());
  const idxCondition = headers.indexOf("condition");
  const idxClass = headers.indexOf("class");
  const idxPrecision = headers.indexOf("precision");
  const idxRecall = headers.indexOf("recall");
  const idxF1 = headers.indexOf("f1");
  const idxSupport = headers.indexOf("support");

  if (idxCondition < 0 || idxClass < 0) return {};

  const result: Partial<Record<LightingConditionKey, Record<string, PerClassMetric>>> = {};
  for (let i = 1; i < lines.length; i += 1) {
    const cols = lines[i].split(",").map((c) => c.trim());
    const cond = cols[idxCondition] as LightingConditionKey;
    const className = cols[idxClass];
    if (!cond || !className) continue;
    if (!result[cond]) result[cond] = {};
    result[cond]![className] = {
      precision: idxPrecision >= 0 ? toFiniteNumberOrNull(cols[idxPrecision]) : null,
      recall: idxRecall >= 0 ? toFiniteNumberOrNull(cols[idxRecall]) : null,
      "f1-score": idxF1 >= 0 ? toFiniteNumberOrNull(cols[idxF1]) : null,
      support: idxSupport >= 0 ? toFiniteNumberOrNull(cols[idxSupport]) : null,
    };
  }
  return result;
}

export function normalizeMetricsJson(
  raw: Record<string, unknown>,
  meta: {
    id: string;
    title?: string;
    origin?: "experiment_report" | "demo_fixture";
    sourcePath?: string;
    csvFallback?: Partial<Record<LightingConditionKey, Record<string, PerClassMetric>>>;
    historySnapshot?: TrainingHistoryEpoch[] | null;
    learningCurvesUrl?: string | null;
  }
): ExperimentReport {
  const labelsRaw = Array.isArray(raw.labels)
    ? raw.labels.filter((item): item is string => typeof item === "string" && item.trim().length > 0)
    : [];
  const labels = labelsRaw.length > 0 ? labelsRaw : [...DEFAULT_EMOTION_ORDER];

  const preprocessingRaw =
    raw.preprocessing && typeof raw.preprocessing === "object"
      ? (raw.preprocessing as Record<string, unknown>)
      : {};

  const conditionsRaw =
    raw.conditions && typeof raw.conditions === "object"
      ? (raw.conditions as Record<string, unknown>)
      : {};

  const conditions: Partial<Record<LightingConditionKey, ConditionMetrics>> = {};
  for (const condKey of LIGHTING_CONDITION_ORDER) {
    const condObj = conditionsRaw[condKey];
    if (!condObj || typeof condObj !== "object") continue;
    const c = condObj as Record<string, unknown>;
    const rawPerClass =
      c.per_class && typeof c.per_class === "object"
        ? (c.per_class as Record<string, Record<string, unknown>>)
        : {};
    const csvCond = meta.csvFallback?.[condKey] ?? {};

    const perClass: Record<string, PerClassMetric> = {};
    for (const label of labels) {
      const entry = rawPerClass[label] ?? {};
      const fallback = csvCond[label];
      perClass[label] = {
        precision: toFiniteNumberOrNull(entry.precision) ?? fallback?.precision ?? null,
        recall: toFiniteNumberOrNull(entry.recall) ?? fallback?.recall ?? null,
        "f1-score": toFiniteNumberOrNull(entry["f1-score"]) ?? fallback?.["f1-score"] ?? null,
        support: toFiniteNumberOrNull(entry.support) ?? fallback?.support ?? null,
      };
    }

    const matrixRaw = Array.isArray(c.confusion_matrix) ? c.confusion_matrix : [];
    const confusionMatrix = matrixRaw.map((row) =>
      Array.isArray(row) ? row.map((cell) => toFiniteNumberOrNull(cell) ?? 0) : []
    );

    conditions[condKey] = {
      samples: toFiniteNumberOrNull(c.samples),
      accuracy: toFiniteNumberOrNull(c.accuracy),
      macro_f1: toFiniteNumberOrNull(c.macro_f1),
      per_class: perClass,
      confusion_matrix: confusionMatrix,
      description: typeof c.description === "string" ? c.description : undefined,
    };
  }

  return {
    id: meta.id,
    title: meta.title || meta.id,
    origin: meta.origin ?? "experiment_report",
    checkpoint: typeof raw.checkpoint === "string" ? raw.checkpoint : "—",
    checkpoint_sha256:
      typeof raw.checkpoint_sha256 === "string" && raw.checkpoint_sha256.trim()
        ? raw.checkpoint_sha256.trim()
        : null,
    model: typeof raw.model === "string" ? raw.model : "unknown",
    initialization:
      typeof raw.initialization === "string" ? raw.initialization : "legacy/unspecified",
    split: typeof raw.split === "string" ? raw.split : "unknown",
    sampled_smoke_test: Boolean(raw.sampled_smoke_test),
    labels,
    preprocessing: {
      img_size: toFiniteNumberOrNull(preprocessingRaw.img_size),
      mode:
        typeof preprocessingRaw.mode === "string" && preprocessingRaw.mode.trim()
          ? preprocessingRaw.mode.trim()
          : typeof preprocessingRaw.clahe === "boolean"
            ? preprocessingRaw.clahe
              ? "lab_clahe"
              : "rgb"
            : null,
      clahe: typeof preprocessingRaw.clahe === "boolean" ? preprocessingRaw.clahe : null,
      gamma: typeof preprocessingRaw.gamma === "boolean" ? preprocessingRaw.gamma : null,
    },
    horizontal_flip_tta:
      typeof raw.horizontal_flip_tta === "boolean" ? raw.horizontal_flip_tta : null,
    conditions,
    historySnapshot: meta.historySnapshot ?? null,
    learningCurvesUrl: meta.learningCurvesUrl ?? null,
    sourcePath: meta.sourcePath,
  };
}

/**
 * Determine whether Run A and Run B share a verified experimental basis for side-by-side comparison.
 * Rules match `README.md` and coursework evaluation guidelines:
 * - Same split (`val` or `test`) and matching sample counts on shared conditions.
 * - No mixing full run with `sampled_smoke_test = true`, nor mixing `legacy/unspecified` with `random`.
 * - Inference-only ablation (e.g., TTA on vs off with same architecture & training preprocessing)
 *   must share the exact `checkpoint_sha256`.
 */
export function evaluateComparisonBasis(
  runA: ExperimentReport | null,
  runB: ExperimentReport | null
): ComparisonBasisResult {
  if (!runA || !runB) {
    return {
      comparable: false,
      mode: "single",
      reasonVi: "Đang xem đơn lẻ một lần chạy.",
    };
  }
  if (runA.id === runB.id) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi: "Chưa đủ thông tin để đối chiếu trực tiếp: đang chọn cùng một lần chạy.",
    };
  }
  if (runA.origin !== runB.origin) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi:
        "Chưa đủ thông tin để đối chiếu trực tiếp: không đối chiếu báo cáo thực nghiệm thật với dữ liệu minh họa.",
    };
  }
  if (!runA.split || !runB.split || runA.split === "unknown" || runB.split === "unknown") {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi: "Chưa đủ thông tin để đối chiếu trực tiếp: thiếu thông tin tập đánh giá (split).",
    };
  }
  if (runA.split !== runB.split) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi: `Chưa đủ thông tin để đối chiếu trực tiếp: khác tập dữ liệu (${runA.split} vs ${runB.split}).`,
    };
  }
  if (runA.sampled_smoke_test !== runB.sampled_smoke_test) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi:
        "Chưa đủ thông tin để đối chiếu trực tiếp: một báo cáo là Kiểm thử nhanh (sampled_smoke_test = true).",
    };
  }

  const sharedConditions = LIGHTING_CONDITION_ORDER.filter(
    (c) => runA.conditions[c] && runB.conditions[c]
  );
  if (sharedConditions.length === 0) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi:
        "Chưa đủ thông tin để đối chiếu trực tiếp: hai lần chạy không có điều kiện ánh sáng chung.",
    };
  }
  for (const cond of sharedConditions) {
    const sA = runA.conditions[cond]?.samples;
    const sB = runB.conditions[cond]?.samples;
    if (sA === null || sB === null || sA !== sB) {
      return {
        comparable: false,
        mode: "not_comparable",
        reasonVi: `Chưa đủ thông tin để đối chiếu trực tiếp: số ảnh đánh giá ở điều kiện ${cond} không khớp (${sA ?? "—"} vs ${sB ?? "—"}).`,
      };
    }
  }

  if (
    runA.initialization === "legacy/unspecified" ||
    runB.initialization === "legacy/unspecified" ||
    runA.initialization !== runB.initialization
  ) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi:
        "Chưa đủ thông tin để đối chiếu trực tiếp: chưa xác minh cùng nguồn gốc khởi tạo trọng số (ví dụ checkpoint cũ chưa rõ nguồn gốc).",
    };
  }

  if (runA.checkpoint_sha256 && runB.checkpoint_sha256 && runA.checkpoint_sha256 === runB.checkpoint_sha256) {
    return {
      comparable: true,
      mode: "inference_ablation",
      reasonVi:
        "Đối chiếu hợp lệ trên cùng checkpoint (cùng SHA-256) và cùng tập ảnh — phù hợp khảo sát TTA hoặc tùy chọn suy luận.",
    };
  }

  const modeA = runA.preprocessing.mode ?? (runA.preprocessing.clahe ? "lab_clahe" : "rgb");
  const modeB = runB.preprocessing.mode ?? (runB.preprocessing.clahe ? "lab_clahe" : "rgb");
  const sameTrainingRecipe =
    runA.model === runB.model &&
    modeA === modeB &&
    runA.preprocessing.clahe === runB.preprocessing.clahe &&
    runA.preprocessing.gamma === runB.preprocessing.gamma &&
    runA.preprocessing.img_size === runB.preprocessing.img_size;

  if (sameTrainingRecipe && runA.horizontal_flip_tta !== runB.horizontal_flip_tta) {
    return {
      comparable: false,
      mode: "not_comparable",
      reasonVi:
        "Chưa đủ thông tin để đối chiếu trực tiếp: khảo sát TTA / tùy chọn suy luận cần dùng cùng một checkpoint (trùng mã SHA-256).",
    };
  }

  return {
    comparable: true,
    mode: "architecture_or_training",
    reasonVi: `Đối chiếu hợp lệ trên cùng tập ${runA.split.toUpperCase()} (${runA.initialization === "random" ? "khởi tạo ngẫu nhiên" : runA.initialization}) và cùng số mẫu đánh giá.`,
  };
}

/**
 * Load static reports prepared from `reports/<run>/metrics.json` in `/public/reports/manifest.json`.
 */
export async function loadStaticReports(signal?: AbortSignal): Promise<ExperimentReport[]> {
  try {
    const res = await fetch("/reports/manifest.json", { signal, cache: "no-store" });
    if (!res.ok) return [];
    const manifest = (await res.json()) as ReportManifest;
    if (!manifest || !Array.isArray(manifest.reports) || manifest.reports.length === 0) {
      return [];
    }

    const loaded = await Promise.all(
      manifest.reports.map(async (entry) => {
        const metricsRes = await fetch(entry.metricsPath, { signal, cache: "no-store" });
        if (!metricsRes.ok) return null;
        const rawMetrics = (await metricsRes.json()) as Record<string, unknown>;

        let csvFallback: Partial<Record<LightingConditionKey, Record<string, PerClassMetric>>> | undefined;
        if (entry.perClassCsvPath) {
          try {
            const csvRes = await fetch(entry.perClassCsvPath, { signal, cache: "no-store" });
            if (csvRes.ok) {
              csvFallback = parsePerClassCsv(await csvRes.text());
            }
          } catch (err) {
            if (!isAbortError(err)) {
              console.warn(`[reportAdapter] Optional per_class.csv load failed for ${entry.id}:`, err);
            }
          }
        }

        let historySnapshot: TrainingHistoryEpoch[] | null = null;
        if (entry.historySnapshotPath) {
          try {
            const histRes = await fetch(entry.historySnapshotPath, { signal, cache: "no-store" });
            if (histRes.ok) {
              const parsed = await histRes.json();
              if (Array.isArray(parsed)) historySnapshot = parsed as TrainingHistoryEpoch[];
            }
          } catch (err) {
            if (!isAbortError(err)) {
              console.warn(`[reportAdapter] Optional history_snapshot.json load failed for ${entry.id}:`, err);
            }
          }
        }

        return normalizeMetricsJson(rawMetrics, {
          id: entry.id,
          title: entry.title ?? entry.id,
          origin: "experiment_report",
          sourcePath: entry.metricsPath,
          csvFallback,
          historySnapshot,
          learningCurvesUrl: entry.learningCurvesPath ?? null,
        });
      })
    );

    return loaded.filter((item): item is ExperimentReport => item !== null);
  } catch (err) {
    if (!isAbortError(err)) {
      console.warn("[reportAdapter] Failed to load static reports manifest:", err);
    }
    return [];
  }
}

/**
 * Parse local user-selected `reports/` files (`metrics.json`, `per_class.csv`, `history_snapshot.json`, `learning_curves.png`).
 */
export async function parseUploadedReportFiles(files: FileList | File[]): Promise<ExperimentReport[]> {
  const list = Array.from(files);
  const grouped = new Map<
    string,
    {
      metrics?: File;
      perClassCsv?: File;
      history?: File;
      curves?: File;
    }
  >();

  for (const file of list) {
    const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
    const parts = rel.split("/").filter(Boolean);
    const filename = parts[parts.length - 1].toLowerCase();
    const folderId = parts.length >= 2 ? parts[parts.length - 2] : file.name.replace(/\.json$/i, "");

    if (!grouped.has(folderId)) grouped.set(folderId, {});
    const bucket = grouped.get(folderId)!;

    if (filename === "metrics.json" || (parts.length === 1 && filename.endsWith(".json") && !filename.includes("history"))) {
      bucket.metrics = file;
    } else if (filename === "per_class.csv") {
      bucket.perClassCsv = file;
    } else if (filename === "history_snapshot.json") {
      bucket.history = file;
    } else if (filename === "learning_curves.png") {
      bucket.curves = file;
    }
  }

  const reports: ExperimentReport[] = [];
  for (const [id, bucket] of grouped.entries()) {
    if (!bucket.metrics) continue;
    try {
      const raw = JSON.parse(await bucket.metrics.text()) as Record<string, unknown>;
      const csvFallback = bucket.perClassCsv
        ? parsePerClassCsv(await bucket.perClassCsv.text())
        : undefined;
      let historySnapshot: TrainingHistoryEpoch[] | null = null;
      if (bucket.history) {
        const parsed = JSON.parse(await bucket.history.text());
        if (Array.isArray(parsed)) historySnapshot = parsed as TrainingHistoryEpoch[];
      }
      const learningCurvesUrl = bucket.curves ? URL.createObjectURL(bucket.curves) : null;
      reports.push(
        normalizeMetricsJson(raw, {
          id,
          title: id,
          origin: "experiment_report",
          sourcePath: `Tệp cục bộ (${id})`,
          csvFallback,
          historySnapshot,
          learningCurvesUrl,
        })
      );
    } catch (err) {
      console.warn(`[reportAdapter] Skipped invalid uploaded report '${id}':`, err);
    }
  }
  return reports;
}
