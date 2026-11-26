import { type ChangeEvent } from "react";
import { FolderOpen, Sparkles } from "lucide-react";
import {
  LIGHTING_CONDITION_META,
  LIGHTING_CONDITION_ORDER,
  type LightingConditionKey,
} from "../../constants/emotions";
import type { ExperimentReport } from "../../types/fer";

interface ReportFilterBarProps {
  splitFilter: "val" | "test";
  onChangeSplitFilter: (split: "val" | "test") => void;
  availableRuns: ExperimentReport[];
  runAId: string;
  onChangeRunA: (id: string) => void;
  runBId: string;
  onChangeRunB: (id: string) => void;
  condition: LightingConditionKey;
  onChangeCondition: (cond: LightingConditionKey) => void;
  onUploadFiles: (files: FileList) => void;
  hasRealReports: boolean;
  demoMode: boolean;
  onEnableDemoMode: () => void;
}

export function ReportFilterBar({
  splitFilter,
  onChangeSplitFilter,
  availableRuns,
  runAId,
  onChangeRunA,
  runBId,
  onChangeRunB,
  condition,
  onChangeCondition,
  onUploadFiles,
  hasRealReports,
  demoMode,
  onEnableDemoMode,
}: ReportFilterBarProps) {
  const handleFiles = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onUploadFiles(e.target.files);
    }
    e.target.value = "";
  };

  return (
    <section
      aria-label="Bộ lọc báo cáo thực nghiệm"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-4 sm:p-5 space-y-4"
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {/* Tập dữ liệu */}
        <div className="space-y-1.5">
          <span className="block text-xs font-medium text-[#94A3B8]">
            Tập dữ liệu
          </span>
          <div
            role="group"
            aria-label="Chọn tập dữ liệu"
            className="grid grid-cols-2 rounded-lg border border-[#253349] bg-[#0B1220] p-1"
          >
            {(
              [
                { id: "test", label: "Test" },
                { id: "val", label: "Validation" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onChangeSplitFilter(opt.id)}
                aria-pressed={splitFilter === opt.id}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                  splitFilter === opt.id
                    ? "bg-[#2DD4BF] text-[#0B1220]"
                    : "text-[#94A3B8] hover:text-[#F1F5F9]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Lần chạy A */}
        <div className="space-y-1.5">
          <label htmlFor="select-run-a" className="block text-xs font-medium text-[#94A3B8]">
            Lần chạy A <span className="text-[#2DD4BF]">●</span>
          </label>
          <select
            id="select-run-a"
            value={runAId}
            onChange={(e) => onChangeRunA(e.target.value)}
            disabled={availableRuns.length === 0}
            className="w-full rounded-lg border border-[#253349] bg-[#0B1220] px-3 py-2 text-sm text-[#F1F5F9] disabled:opacity-50"
          >
            {availableRuns.length === 0 ? (
              <option value="">Không có báo cáo cho tập này</option>
            ) : (
              availableRuns.map((run) => (
                <option key={run.id} value={run.id}>
                  {run.title}
                </option>
              ))
            )}
          </select>
        </div>

        {/* Lần chạy B */}
        <div className="space-y-1.5">
          <label htmlFor="select-run-b" className="block text-xs font-medium text-[#94A3B8]">
            Lần chạy B (đối chiếu) <span className="text-[#38BDF8]">●</span>
          </label>
          <select
            id="select-run-b"
            value={runBId}
            onChange={(e) => onChangeRunB(e.target.value)}
            disabled={availableRuns.length === 0}
            className="w-full rounded-lg border border-[#253349] bg-[#0B1220] px-3 py-2 text-sm text-[#F1F5F9] disabled:opacity-50"
          >
            <option value="">— Để trống (xem 1 lần chạy) —</option>
            {availableRuns.map((run) => (
              <option key={run.id} value={run.id}>
                {run.title}
              </option>
            ))}
          </select>
        </div>

        {/* Điều kiện ánh sáng */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="select-condition" className="text-xs font-medium text-[#94A3B8]">
              Điều kiện ánh sáng
            </label>
            <span className="text-[11px] text-[#F59E0B]">
              {condition === "clean" ? "Ảnh gốc" : "Ánh sáng mô phỏng"}
            </span>
          </div>
          <select
            id="select-condition"
            value={condition}
            onChange={(e) => onChangeCondition(e.target.value as LightingConditionKey)}
            className="w-full rounded-lg border border-[#253349] bg-[#0B1220] px-3 py-2 text-sm text-[#F1F5F9]"
          >
            {LIGHTING_CONDITION_ORDER.map((key) => (
              <option key={key} value={key}>
                {LIGHTING_CONDITION_META[key].labelVi} ({key})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Condition quick pills + Upload real reports */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#253349] pt-3">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Chọn nhanh điều kiện ánh sáng">
          {LIGHTING_CONDITION_ORDER.map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => onChangeCondition(key)}
              aria-pressed={condition === key}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                condition === key
                  ? "border-[#2DD4BF] bg-[#2DD4BF]/15 text-[#2DD4BF]"
                  : "border-[#253349] bg-[#0B1220] text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              {LIGHTING_CONDITION_META[key].labelVi}
            </button>
          ))}
          <span className="ml-1 text-xs text-[#94A3B8]">
            {LIGHTING_CONDITION_META[condition].simulationNote}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#253349] bg-[#0B1220] px-3 py-1.5 text-xs font-medium text-[#F1F5F9] hover:border-[#2DD4BF]/60">
            <FolderOpen className="h-3.5 w-3.5 text-[#2DD4BF]" strokeWidth={1.75} aria-hidden="true" />
            <span>Nạp metrics.json / thư mục reports</span>
            <input
              type="file"
              accept=".json,.csv,.png"
              multiple
              onChange={handleFiles}
              className="sr-only"
            />
          </label>

          {!hasRealReports && !demoMode && (
            <button
              type="button"
              onClick={onEnableDemoMode}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#F59E0B]/50 bg-[#F59E0B]/15 px-3 py-1.5 text-xs font-medium text-[#F59E0B] hover:bg-[#F59E0B]/25"
            >
              <Sparkles className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>Xem dữ liệu minh họa</span>
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
