import { getEmotionViLabel } from "../../constants/emotions";
import type { PerClassMetric } from "../../types/fer";
import { formatInteger, formatPercent } from "../../utils/formatters";

interface PerClassTableProps {
  labels: string[];
  perClass: Record<string, PerClassMetric>;
  runLabel: string;
  conditionLabel: string;
}

export function PerClassTable({
  labels,
  perClass,
  runLabel,
  conditionLabel,
}: PerClassTableProps) {
  return (
    <section
      aria-labelledby="per-class-table-title"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4"
    >
      <div>
        <h3 id="per-class-table-title" className="text-base font-semibold text-[#F1F5F9]">
          Kết quả theo lớp
        </h3>
        <p className="text-xs text-[#94A3B8] mt-0.5">
          {runLabel} · Điều kiện: {conditionLabel}
        </p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="border-b border-[#253349] text-xs text-[#94A3B8]">
              <th scope="col" className="py-2.5 pr-3 text-left font-medium">
                Biểu cảm
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Precision
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                Recall
              </th>
              <th scope="col" className="px-3 py-2.5 text-right font-medium">
                F1
              </th>
              <th scope="col" className="py-2.5 pl-3 text-right font-medium">
                Số mẫu
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#253349]/70">
            {labels.map((label) => {
              const row = perClass[label];
              return (
                <tr key={label} className="hover:bg-[#17253B]/60">
                  <td className="py-2.5 pr-3 font-medium text-[#F1F5F9]">
                    {getEmotionViLabel(label)}
                    <span className="ml-1.5 text-xs text-[#94A3B8]">({label})</span>
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-[#F1F5F9]">
                    {formatPercent(row?.precision, 1)}
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-[#F1F5F9]">
                    {formatPercent(row?.recall, 1)}
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums font-semibold text-[#2DD4BF]">
                    {formatPercent(row?.["f1-score"], 1)}
                  </td>
                  <td className="py-2.5 pl-3 text-right tabular-nums text-[#94A3B8]">
                    {formatInteger(row?.support)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
