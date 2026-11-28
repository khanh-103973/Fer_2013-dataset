import { useState } from "react";
import { ChevronDown, ChevronUp, FileCheck2 } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatPreprocessModeLabel } from "../../adapters/inferenceAdapter";
import type { ExperimentReport } from "../../types/fer";
import { StatusBadge } from "../common/StatusBadge";

interface RunMetadataPanelProps {
  run: ExperimentReport;
  accentLabel: string;
}

function boolLabel(val: boolean | null): string {
  if (val === null) return "—";
  return val ? "Bật" : "Tắt";
}

function initLabel(init: string): string {
  if (init === "random") return "Khởi tạo ngẫu nhiên (từ đầu)";
  if (init === "legacy/unspecified") return "Checkpoint cũ / chưa rõ nguồn";
  return init || "—";
}

export function RunMetadataPanel({ run, accentLabel }: RunMetadataPanelProps) {
  const [curvesOpen, setCurvesOpen] = useState(false);

  const hasCurves =
    (run.historySnapshot && run.historySnapshot.length > 0) ||
    Boolean(run.learningCurvesUrl);

  return (
    <section className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileCheck2 className="h-4 w-4 text-[#2DD4BF]" strokeWidth={1.75} aria-hidden="true" />
          <h3 className="text-base font-semibold text-[#F1F5F9]">
            Thông tin lần chạy ({accentLabel}): {run.id}
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {run.sampled_smoke_test && (
            <StatusBadge tone="amber" label="Kiểm thử nhanh" />
          )}
          <StatusBadge
            tone={run.origin === "experiment_report" ? "teal" : "amber"}
            label={
              run.origin === "experiment_report"
                ? "Báo cáo thực nghiệm"
                : "Dữ liệu minh họa"
            }
          />
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
          <dt className="text-[#94A3B8]">Kiến trúc</dt>
          <dd className="mt-1 font-semibold text-[#F1F5F9]">
            {run.model === "cnn"
              ? "CNN tự thiết kế"
              : run.model === "resnet50"
                ? "ResNet-50"
                : run.model}
          </dd>
        </div>
        <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
          <dt className="text-[#94A3B8]">Khởi tạo trọng số</dt>
          <dd className="mt-1 font-medium text-[#F1F5F9]">
            {initLabel(run.initialization)}
          </dd>
        </div>
        <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
          <dt className="text-[#94A3B8]">Split</dt>
          <dd className="mt-1 font-semibold uppercase text-[#F1F5F9]">
            {run.split || "—"}
          </dd>
        </div>
        <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
          <dt className="text-[#94A3B8]">Tiền xử lý ảnh</dt>
          <dd className="mt-1 font-medium text-[#F1F5F9]">
            {formatPreprocessModeLabel(run.preprocessing.mode, run.preprocessing.clahe)}
          </dd>
        </div>
        <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
          <dt className="text-[#94A3B8]">Dynamic Gamma</dt>
          <dd className="mt-1 font-medium text-[#F1F5F9]">
            {boolLabel(run.preprocessing.gamma)}
          </dd>
        </div>
        <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
          <dt className="text-[#94A3B8]">TTA (lật ngang)</dt>
          <dd className="mt-1 font-medium text-[#F1F5F9]">
            {boolLabel(run.horizontal_flip_tta)}
          </dd>
        </div>
      </dl>

      <div className="rounded-lg border border-[#253349] bg-[#0B1220] px-3.5 py-2.5 text-xs">
        <span className="text-[#94A3B8]">Mã SHA-256 checkpoint: </span>
        <span className="break-all font-mono text-[#F1F5F9]">
          {run.checkpoint_sha256 ?? "—"}
        </span>
      </div>

      {hasCurves && (
        <div className="border-t border-[#253349] pt-3">
          <button
            type="button"
            onClick={() => setCurvesOpen((prev) => !prev)}
            aria-expanded={curvesOpen}
            className="inline-flex items-center gap-2 text-xs font-semibold text-[#2DD4BF] hover:text-[#5EEAD4]"
          >
            {curvesOpen ? (
              <ChevronUp className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <ChevronDown className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            )}
            <span>
              {curvesOpen
                ? "Ẩn đường cong huấn luyện"
                : "Mở đường cong huấn luyện (history_snapshot / learning_curves)"}
            </span>
          </button>

          {curvesOpen && (
            <div className="mt-4 space-y-4">
              {run.historySnapshot && run.historySnapshot.length > 0 && (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <div className="h-56 rounded-lg border border-[#253349] bg-[#0B1220] p-3">
                    <div className="mb-2 text-xs font-medium text-[#94A3B8]">
                      Loss (Train / Validation)
                    </div>
                    <ResponsiveContainer width="100%" height="88%">
                      <LineChart data={run.historySnapshot}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#253349" />
                        <XAxis dataKey="epoch" tick={{ fill: "#94A3B8", fontSize: 11 }} />
                        <YAxis tick={{ fill: "#94A3B8", fontSize: 11 }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0B1220",
                            borderColor: "#253349",
                            fontSize: "12px",
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: "11px" }} />
                        <Line
                          type="monotone"
                          dataKey="train_loss"
                          name="Train Loss"
                          stroke="#2DD4BF"
                          dot={false}
                          strokeWidth={2}
                        />
                        <Line
                          type="monotone"
                          dataKey="val_loss"
                          name="Val Loss"
                          stroke="#38BDF8"
                          dot={false}
                          strokeWidth={2}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="h-56 rounded-lg border border-[#253349] bg-[#0B1220] p-3">
                    <div className="mb-2 text-xs font-medium text-[#94A3B8]">
                      Accuracy & Validation Macro-F1
                    </div>
                    <ResponsiveContainer width="100%" height="88%">
                      <LineChart data={run.historySnapshot}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#253349" />
                        <XAxis dataKey="epoch" tick={{ fill: "#94A3B8", fontSize: 11 }} />
                        <YAxis
                          domain={[0, 1]}
                          tickFormatter={(v) => `${Math.round(v * 100)}%`}
                          tick={{ fill: "#94A3B8", fontSize: 11 }}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0B1220",
                            borderColor: "#253349",
                            fontSize: "12px",
                          }}
                          formatter={(val: unknown) =>
                            typeof val === "number" ? `${(val * 100).toFixed(2)}%` : "—"
                          }
                        />
                        <Legend wrapperStyle={{ fontSize: "11px" }} />
                        <Line
                          type="monotone"
                          dataKey="train_accuracy"
                          name="Train Acc"
                          stroke="#2DD4BF"
                          dot={false}
                          strokeWidth={2}
                        />
                        <Line
                          type="monotone"
                          dataKey="val_accuracy"
                          name="Val Acc"
                          stroke="#38BDF8"
                          dot={false}
                          strokeWidth={2}
                        />
                        <Line
                          type="monotone"
                          dataKey="val_macro_f1"
                          name="Val Macro-F1"
                          stroke="#F59E0B"
                          dot={false}
                          strokeWidth={2}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {run.learningCurvesUrl && (
                <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3">
                  <div className="mb-2 text-xs font-medium text-[#94A3B8]">
                    Ảnh biểu đồ từ báo cáo (<code className="font-mono text-[#F1F5F9]">learning_curves.png</code>)
                  </div>
                  <img
                    src={run.learningCurvesUrl}
                    alt={`Đường cong huấn luyện của ${run.id}`}
                    className="w-full rounded border border-[#253349]"
                  />
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
