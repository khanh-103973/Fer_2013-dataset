import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, FileWarning, FolderOpen, X } from "lucide-react";
import {
  evaluateComparisonBasis,
  loadStaticReports,
  parseUploadedReportFiles,
} from "../adapters/reportAdapter";
import { StatusBadge } from "../components/common/StatusBadge";
import { ConditionComparisonCharts } from "../components/results/ConditionComparisonCharts";
import { ConfusionMatrix7x7 } from "../components/results/ConfusionMatrix7x7";
import { MetricCard } from "../components/results/MetricCard";
import { PerClassTable } from "../components/results/PerClassTable";
import { ReportFilterBar } from "../components/results/ReportFilterBar";
import { RunMetadataPanel } from "../components/results/RunMetadataPanel";
import {
  LIGHTING_CONDITION_META,
  type LightingConditionKey,
} from "../constants/emotions";
import { DEMO_EXPERIMENT_REPORTS } from "../data/demoFixtures";
import type { ExperimentReport } from "../types/fer";
import { formatDeltaPoints, formatInteger, formatPercent } from "../utils/formatters";

interface ResultsPageProps {
  demoMode: boolean;
  onEnableDemoMode: () => void;
}

export function ResultsPage({ demoMode, onEnableDemoMode }: ResultsPageProps) {
  const [staticReports, setStaticReports] = useState<ExperimentReport[]>([]);
  const [uploadedReports, setUploadedReports] = useState<ExperimentReport[]>([]);
  const uploadedUrlsRef = useRef<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploadFeedback, setUploadFeedback] = useState<{
    tone: "error" | "success";
    message: string;
  } | null>(null);

  const [splitFilter, setSplitFilter] = useState<"val" | "test">("test");
  const [condition, setCondition] = useState<LightingConditionKey>("clean");
  const [runAId, setRunAId] = useState<string>("");
  const [runBId, setRunBId] = useState<string>("");
  const [matrixTarget, setMatrixTarget] = useState<"A" | "B">("A");

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    loadStaticReports(controller.signal)
      .then((loaded) => {
        setStaticReports(loaded);
        setLoading(false);
      })
      .catch(() => setLoading(false));
    return () => controller.abort();
  }, []);

  const realReports = useMemo(
    () => [...uploadedReports, ...staticReports],
    [uploadedReports, staticReports]
  );

  // Use real reports if available; use fixture reports ONLY when demoMode is enabled
  const activePool = useMemo(() => {
    if (demoMode) return DEMO_EXPERIMENT_REPORTS;
    return realReports;
  }, [demoMode, realReports]);

  const runsForSplit = useMemo(() => {
    const exact = activePool.filter(
      (r) => r.split.toLowerCase() === splitFilter
    );
    return exact;
  }, [activePool, splitFilter]);

  useEffect(() => {
    uploadedUrlsRef.current = uploadedReports
      .map((r) => r.learningCurvesUrl)
      .filter((url): url is string => Boolean(url && url.startsWith("blob:")));
  }, [uploadedReports]);

  useEffect(() => {
    return () => {
      uploadedUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    };
  }, []);

  useEffect(() => {
    if (runsForSplit.length === 0) {
      setRunAId("");
      setRunBId("");
      return;
    }
    if (!runsForSplit.some((r) => r.id === runAId)) {
      const preferred =
        runsForSplit.find((r) => r.id === "test_cnn_hsv_hist_30ep") ??
        runsForSplit.find((r) => r.id.includes("_30ep")) ??
        runsForSplit[0];
      setRunAId(preferred.id);
    }
    if (runBId && !runsForSplit.some((r) => r.id === runBId)) {
      setRunBId("");
    }
  }, [runsForSplit, runAId, runBId]);

  const runA = runsForSplit.find((r) => r.id === runAId) ?? null;
  const runB = runsForSplit.find((r) => r.id === runBId) ?? null;

  const comparison = useMemo(
    () => evaluateComparisonBasis(runA, runB),
    [runA, runB]
  );

  const handleUploadFiles = async (files: FileList) => {
    const parsed = await parseUploadedReportFiles(files);
    if (parsed.length === 0) {
      setUploadFeedback({
        tone: "error",
        message:
          "Không tìm thấy tệp metrics.json hợp lệ trong các tệp vừa chọn. Hãy chọn tệp metrics.json hoặc cả thư mục kết quả từ reports/.",
      });
      return;
    }
    setUploadedReports((prev) => {
      const ids = new Set(parsed.map((p) => p.id));
      prev.forEach((item) => {
        if (ids.has(item.id) && item.learningCurvesUrl?.startsWith("blob:")) {
          URL.revokeObjectURL(item.learningCurvesUrl);
        }
      });
      return [...parsed, ...prev.filter((p) => !ids.has(p.id))];
    });
    const firstSplit = parsed[0].split.toLowerCase();
    if (firstSplit === "val" || firstSplit === "test") {
      setSplitFilter(firstSplit);
    }
    setRunAId(parsed[0].id);
    setUploadFeedback({
      tone: "success",
      message: `Đã nạp thành công ${parsed.length} báo cáo cục bộ (${parsed.map((p) => p.id).join(", ")}).`,
    });
  };

  const condA = runA?.conditions[condition] ?? null;
  const condB = comparison.comparable ? runB?.conditions[condition] ?? null : null;

  const accDelta = formatDeltaPoints(condA?.accuracy, condB?.accuracy);
  const f1Delta = formatDeltaPoints(condA?.macro_f1, condB?.macro_f1);

  const activeMatrixRun =
    matrixTarget === "B" && runB && comparison.comparable ? runB : runA;
  const activeMatrixCond = activeMatrixRun?.conditions[condition] ?? null;

  return (
    <div className="space-y-5">
      {/* Header */}
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#F1F5F9]">
            Kết quả thực nghiệm
          </h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Đọc và đối chiếu số liệu từ báo cáo đánh giá (
            <code className="font-mono text-xs text-[#F1F5F9]">metrics.json</code> &amp;{" "}
            <code className="font-mono text-xs text-[#F1F5F9]">per_class.csv</code>)
          </p>
        </div>

        <StatusBadge
          tone={demoMode ? "amber" : realReports.length > 0 ? "teal" : "neutral"}
          label={
            demoMode
              ? "Dữ liệu minh họa"
              : realReports.length > 0
                ? "Báo cáo thực nghiệm"
                : "Chưa có báo cáo"
          }
        />
      </header>

      {/* Filter Bar */}
      <ReportFilterBar
        splitFilter={splitFilter}
        onChangeSplitFilter={setSplitFilter}
        availableRuns={runsForSplit}
        runAId={runAId}
        onChangeRunA={setRunAId}
        runBId={runBId}
        onChangeRunB={setRunBId}
        condition={condition}
        onChangeCondition={setCondition}
        onUploadFiles={handleUploadFiles}
        hasRealReports={realReports.length > 0}
        demoMode={demoMode}
        onEnableDemoMode={onEnableDemoMode}
      />

      {/* Upload feedback banner */}
      {uploadFeedback && (
        <div
          role={uploadFeedback.tone === "error" ? "alert" : "status"}
          className={`flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-xs ${
            uploadFeedback.tone === "error"
              ? "border-[#EF4444]/40 bg-[#EF4444]/10 text-[#F1F5F9]"
              : "border-[#2DD4BF]/40 bg-[#2DD4BF]/10 text-[#F1F5F9]"
          }`}
        >
          <div className="flex items-start gap-2.5">
            {uploadFeedback.tone === "error" ? (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#EF4444]" aria-hidden="true" />
            ) : (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#2DD4BF]" aria-hidden="true" />
            )}
            <span>{uploadFeedback.message}</span>
          </div>
          <button
            type="button"
            onClick={() => setUploadFeedback(null)}
            aria-label="Đóng thông báo"
            className="text-[#94A3B8] hover:text-[#F1F5F9]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Loading skeleton while fetching reports manifest */}
      {loading && !demoMode && (
        <section
          aria-busy="true"
          aria-label="Đang tải báo cáo thực nghiệm"
          className="space-y-5 animate-pulse"
        >
          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            {[0, 1, 2].map((idx) => (
              <div
                key={idx}
                className="h-28 rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-3"
              >
                <div className="h-3 w-24 rounded bg-[#253349]" />
                <div className="h-7 w-32 rounded bg-[#253349]" />
              </div>
            ))}
          </div>
          <div className="h-64 rounded-xl border border-[#253349] bg-[#111C2E]" />
        </section>
      )}

      {/* Empty state: no reports loaded */}
      {!loading && runsForSplit.length === 0 && (
        <section className="rounded-xl border border-dashed border-[#253349] bg-[#111C2E] p-8 text-center space-y-3">
          <FileWarning
            className="mx-auto h-9 w-9 text-[#94A3B8]"
            strokeWidth={1.5}
            aria-hidden="true"
          />
          <h2 className="text-base font-semibold text-[#F1F5F9]">
            {activePool.length === 0
              ? "Chưa có báo cáo thực nghiệm được nạp"
              : `Chưa có báo cáo cho tập ${splitFilter === "test" ? "Test" : "Validation"}`}
          </h2>
          <p className="mx-auto max-w-xl text-sm leading-relaxed text-[#94A3B8]">
            {activePool.length === 0
              ? "Chạy `src.evaluate` để xuất thư mục `reports/<tên_lần_chạy>/metrics.json`, sau đó chạy `npm run sync-reports` hoặc bấm nút nạp tệp ở thanh bộ lọc phía trên."
              : "Hãy chuyển bộ lọc Tập dữ liệu sang tập còn lại hoặc nạp thêm báo cáo đánh giá tương ứng."}
          </p>
          {activePool.length === 0 && !demoMode && (
            <div className="pt-1 flex flex-wrap justify-center gap-2.5">
              <button
                type="button"
                onClick={onEnableDemoMode}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#2DD4BF] px-4 py-2 text-sm font-semibold text-[#0B1220] hover:bg-[#5EEAD4]"
              >
                <FolderOpen className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
                <span>Mở chế độ dữ liệu minh họa</span>
              </button>
            </div>
          )}
        </section>
      )}

      {/* Results Content */}
      {runA && (
        <>
          {/* Comparison Basis Warning or Confirmation */}
          {runB && !comparison.comparable && (
            <div
              role="status"
              className="flex items-start gap-3 rounded-xl border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-4 py-3 text-sm text-[#F1F5F9]"
            >
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0 text-[#F59E0B]"
                strokeWidth={1.75}
                aria-hidden="true"
              />
              <div>
                <div className="font-semibold text-[#F59E0B]">
                  Chưa đủ thông tin để đối chiếu trực tiếp
                </div>
                <p className="mt-0.5 text-xs text-[#F1F5F9]/90">
                  {comparison.reasonVi} Đang hiển thị riêng báo cáo A bên dưới.
                </p>
              </div>
            </div>
          )}

          {runB && comparison.comparable && (
            <div className="rounded-xl border border-[#2DD4BF]/30 bg-[#2DD4BF]/8 px-4 py-2.5 text-xs text-[#F1F5F9]">
              <span className="font-semibold text-[#2DD4BF]">Cơ sở đối chiếu hợp lệ: </span>
              <span>{comparison.reasonVi}</span>
            </div>
          )}

          {/* Missing condition alert */}
          {!condA && (
            <div className="rounded-xl border border-[#253349] bg-[#111C2E] p-6 text-center text-sm text-[#94A3B8]">
              Chưa có báo cáo cho điều kiện{" "}
              <strong className="text-[#F1F5F9]">
                {LIGHTING_CONDITION_META[condition].labelVi} ({condition})
              </strong>{" "}
              trong lần chạy <span className="font-mono text-[#F1F5F9]">{runA.id}</span>.
            </div>
          )}

          {/* Three Main Metrics */}
          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            <MetricCard
              title="Accuracy"
              subtitle={`Điều kiện: ${LIGHTING_CONDITION_META[condition].labelVi}`}
              valueA={formatPercent(condA?.accuracy)}
              labelA={runA.id}
              valueB={runB && comparison.comparable ? formatPercent(condB?.accuracy) : null}
              labelB={runB && comparison.comparable ? runB.id : null}
              deltaText={accDelta.text}
              deltaPositive={accDelta.positive}
            />

            <MetricCard
              title="Macro-F1"
              subtitle={`Điều kiện: ${LIGHTING_CONDITION_META[condition].labelVi}`}
              valueA={formatPercent(condA?.macro_f1)}
              labelA={runA.id}
              valueB={runB && comparison.comparable ? formatPercent(condB?.macro_f1) : null}
              labelB={runB && comparison.comparable ? runB.id : null}
              deltaText={f1Delta.text}
              deltaPositive={f1Delta.positive}
            />

            <MetricCard
              title="Số ảnh đánh giá"
              subtitle={`Tập ${runA.split.toUpperCase()} · ${LIGHTING_CONDITION_META[condition].labelVi}`}
              valueA={formatInteger(condA?.samples)}
              labelA={runA.id}
              valueB={runB && comparison.comparable ? formatInteger(condB?.samples) : null}
              labelB={runB && comparison.comparable ? runB.id : null}
            />
          </div>

          {/* Condition Bar Charts */}
          <ConditionComparisonCharts
            runA={runA}
            runB={runB}
            comparable={comparison.comparable}
          />

          {/* Confusion Matrix + Per-Class Table */}
          <div className="space-y-5">
            {runB && comparison.comparable && (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="text-[#94A3B8]">
                  Xem chi tiết ma trận & từng lớp cho:
                </span>
                <button
                  type="button"
                  onClick={() => setMatrixTarget("A")}
                  className={`rounded-md border px-3 py-1 font-medium ${
                    matrixTarget === "A"
                      ? "border-[#2DD4BF] bg-[#2DD4BF]/15 text-[#2DD4BF]"
                      : "border-[#253349] bg-[#111C2E] text-[#94A3B8]"
                  }`}
                >
                  Lần chạy A ({runA.id})
                </button>
                <button
                  type="button"
                  onClick={() => setMatrixTarget("B")}
                  className={`rounded-md border px-3 py-1 font-medium ${
                    matrixTarget === "B"
                      ? "border-[#38BDF8] bg-[#38BDF8]/15 text-[#38BDF8]"
                      : "border-[#253349] bg-[#111C2E] text-[#94A3B8]"
                  }`}
                >
                  Lần chạy B ({runB.id})
                </button>
              </div>
            )}

            {activeMatrixRun && activeMatrixCond ? (
              <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
                <div className="xl:col-span-7">
                  <ConfusionMatrix7x7
                    labels={activeMatrixRun.labels}
                    matrix={activeMatrixCond.confusion_matrix}
                    runLabel={activeMatrixRun.id}
                    conditionLabel={LIGHTING_CONDITION_META[condition].labelVi}
                  />
                </div>
                <div className="xl:col-span-5">
                  <PerClassTable
                    labels={activeMatrixRun.labels}
                    perClass={activeMatrixCond.per_class}
                    runLabel={activeMatrixRun.id}
                    conditionLabel={LIGHTING_CONDITION_META[condition].labelVi}
                  />
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-[#253349] bg-[#111C2E] p-6 text-center text-sm text-[#94A3B8]">
                Chưa có báo cáo cho điều kiện này.
              </div>
            )}
          </div>

          {/* Run Metadata & Training Curves */}
          <RunMetadataPanel run={runA} accentLabel="Lần chạy A" />
          {runB && <RunMetadataPanel run={runB} accentLabel="Lần chạy B" />}
        </>
      )}
    </div>
  );
}
