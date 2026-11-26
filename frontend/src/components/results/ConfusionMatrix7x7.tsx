import { useState } from "react";
import { getEmotionViLabel } from "../../constants/emotions";

interface ConfusionMatrix7x7Props {
  labels: string[];
  matrix: number[][];
  runLabel: string;
  conditionLabel: string;
}

export function ConfusionMatrix7x7({
  labels,
  matrix,
  runLabel,
  conditionLabel,
}: ConfusionMatrix7x7Props) {
  const [normalizeByRow, setNormalizeByRow] = useState(false);
  const [activeCell, setActiveCell] = useState<{ row: number; col: number } | null>(
    null
  );

  const rowSums = matrix.map((row) =>
    row.reduce((sum, val) => sum + (Number.isFinite(val) ? val : 0), 0)
  );
  const maxCount = Math.max(
    1,
    ...matrix.flatMap((row) => row.map((v) => (Number.isFinite(v) ? v : 0)))
  );

  const inspected = activeCell
    ? {
        trueLabel: getEmotionViLabel(labels[activeCell.row] ?? ""),
        predLabel: getEmotionViLabel(labels[activeCell.col] ?? ""),
        count: matrix[activeCell.row]?.[activeCell.col] ?? 0,
        rowTotal: rowSums[activeCell.row] ?? 0,
      }
    : null;

  return (
    <section
      aria-labelledby="confusion-matrix-title"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 id="confusion-matrix-title" className="text-base font-semibold text-[#F1F5F9]">
            Ma trận nhầm lẫn 7 × 7
          </h3>
          <p className="text-xs text-[#94A3B8] mt-0.5">
            {runLabel} · Điều kiện: {conditionLabel} · Trục dọc: Nhãn thật, Trục ngang: Nhãn dự đoán
          </p>
        </div>

        <div
          role="group"
          aria-label="Chế độ hiển thị ma trận nhầm lẫn"
          className="inline-flex rounded-lg border border-[#253349] bg-[#0B1220] p-1 text-xs"
        >
          <button
            type="button"
            onClick={() => setNormalizeByRow(false)}
            aria-pressed={!normalizeByRow}
            className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
              !normalizeByRow
                ? "bg-[#2DD4BF] text-[#0B1220]"
                : "text-[#94A3B8] hover:text-[#F1F5F9]"
            }`}
          >
            Số lượng
          </button>
          <button
            type="button"
            onClick={() => setNormalizeByRow(true)}
            aria-pressed={normalizeByRow}
            className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
              normalizeByRow
                ? "bg-[#2DD4BF] text-[#0B1220]"
                : "text-[#94A3B8] hover:text-[#F1F5F9]"
            }`}
          >
            Tỷ lệ theo hàng (%)
          </button>
        </div>
      </div>

      {/* Matrix table */}
      <div className="overflow-x-auto">
        <div className="min-w-[540px]">
          <div className="mb-2 text-center text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
            Nhãn dự đoán →
          </div>
          <div className="flex items-stretch gap-2">
            <div className="flex items-center justify-center px-1">
              <span
                className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]"
                style={{ writingMode: "vertical-rl", transform: "rotate(180deg)" }}
              >
                Nhãn thật →
              </span>
            </div>

            <table className="w-full border-collapse text-xs">
              <thead>
                <tr>
                  <th className="p-1.5 text-left font-medium text-[#94A3B8]">
                    Thật \ Dự đoán
                  </th>
                  {labels.map((label) => (
                    <th
                      key={label}
                      scope="col"
                      className="p-1.5 text-center font-medium text-[#94A3B8]"
                    >
                      {getEmotionViLabel(label)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {labels.map((rowLabel, rIdx) => {
                  const row = matrix[rIdx] ?? [];
                  const rowSum = rowSums[rIdx] ?? 0;

                  return (
                    <tr key={rowLabel}>
                      <th
                        scope="row"
                        className="whitespace-nowrap py-1.5 pr-2 text-left font-medium text-[#F1F5F9]"
                      >
                        {getEmotionViLabel(rowLabel)}
                      </th>
                      {labels.map((colLabel, cIdx) => {
                        const raw = row[cIdx] ?? 0;
                        const pct = rowSum > 0 ? (raw / rowSum) * 100 : 0;
                        const intensity = normalizeByRow
                          ? pct / 100
                          : raw / maxCount;
                        const isDiag = rIdx === cIdx;
                        const isSelected =
                          activeCell?.row === rIdx && activeCell?.col === cIdx;

                        const bgAlpha = Math.max(0.06, Math.min(0.82, intensity * 0.8));
                        const bgColor = isDiag
                          ? `rgba(45, 212, 191, ${bgAlpha})`
                          : `rgba(56, 189, 248, ${bgAlpha * 0.65})`;

                        return (
                          <td key={`${rowLabel}-${colLabel}`} className="p-0.5">
                            <button
                              type="button"
                              onMouseEnter={() => setActiveCell({ row: rIdx, col: cIdx })}
                              onFocus={() => setActiveCell({ row: rIdx, col: cIdx })}
                              onClick={() => setActiveCell({ row: rIdx, col: cIdx })}
                              style={{ backgroundColor: bgColor }}
                              aria-label={`Nhãn thật ${getEmotionViLabel(rowLabel)}, dự đoán ${getEmotionViLabel(colLabel)}: ${raw} mẫu (${pct.toFixed(1)}%)`}
                              className={`flex h-10 w-full items-center justify-center rounded border text-xs font-medium tabular-nums transition-all ${
                                isSelected
                                  ? "border-[#F1F5F9] ring-1 ring-[#F1F5F9]"
                                  : "border-[#253349]/60"
                              } ${intensity > 0.55 ? "text-[#0B1220] font-semibold" : "text-[#F1F5F9]"}`}
                            >
                              {normalizeByRow ? `${pct.toFixed(0)}%` : raw}
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Selected cell details bar */}
      <div className="rounded-lg border border-[#253349] bg-[#0B1220] px-3.5 py-2.5 text-xs">
        {inspected ? (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[#94A3B8]">
              Nhãn thật:{" "}
              <strong className="text-[#F1F5F9]">{inspected.trueLabel}</strong>{" "}
              → Dự đoán:{" "}
              <strong className="text-[#2DD4BF]">{inspected.predLabel}</strong>
            </span>
            <span className="tabular-nums font-medium text-[#F1F5F9]">
              {inspected.count} / {inspected.rowTotal} mẫu (
              {inspected.rowTotal > 0
                ? ((inspected.count / inspected.rowTotal) * 100).toFixed(1)
                : "0.0"}
              %)
            </span>
          </div>
        ) : (
          <span className="text-[#94A3B8]">
            Rê chuột hoặc bấm vào một ô để xem số lượng và tỷ lệ phần trăm theo hàng.
          </span>
        )}
      </div>
    </section>
  );
}
