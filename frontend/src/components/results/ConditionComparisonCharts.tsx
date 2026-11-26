import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  LIGHTING_CONDITION_META,
  LIGHTING_CONDITION_ORDER,
} from "../../constants/emotions";
import type { ExperimentReport } from "../../types/fer";

interface ConditionComparisonChartsProps {
  runA: ExperimentReport;
  runB: ExperimentReport | null;
  comparable: boolean;
}

export function ConditionComparisonCharts({
  runA,
  runB,
  comparable,
}: ConditionComparisonChartsProps) {
  const showB = Boolean(runB && comparable);

  const accuracyData = LIGHTING_CONDITION_ORDER.map((cond) => {
    const aVal = runA.conditions[cond]?.accuracy;
    const bVal = showB ? runB?.conditions[cond]?.accuracy : undefined;
    return {
      condition: LIGHTING_CONDITION_META[cond].shortVi,
      fullCondition: `${LIGHTING_CONDITION_META[cond].labelVi} (${cond})`,
      runA: typeof aVal === "number" ? Number((aVal * 100).toFixed(2)) : null,
      runB: typeof bVal === "number" ? Number((bVal * 100).toFixed(2)) : null,
    };
  });

  const macroF1Data = LIGHTING_CONDITION_ORDER.map((cond) => {
    const aVal = runA.conditions[cond]?.macro_f1;
    const bVal = showB ? runB?.conditions[cond]?.macro_f1 : undefined;
    return {
      condition: LIGHTING_CONDITION_META[cond].shortVi,
      fullCondition: `${LIGHTING_CONDITION_META[cond].labelVi} (${cond})`,
      runA: typeof aVal === "number" ? Number((aVal * 100).toFixed(2)) : null,
      runB: typeof bVal === "number" ? Number((bVal * 100).toFixed(2)) : null,
    };
  });

  const charts = [
    {
      id: "accuracy-chart",
      title: "Accuracy theo 4 điều kiện ánh sáng",
      subtitle: "Đơn vị: % (Ánh sáng mô phỏng cho Thiếu sáng / Quá sáng / Bóng đổ)",
      data: accuracyData,
    },
    {
      id: "macro-f1-chart",
      title: "Macro-F1 theo 4 điều kiện ánh sáng",
      subtitle: "Đơn vị: % (Trung bình đều 7 lớp biểu cảm)",
      data: macroF1Data,
    },
  ];

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
      {charts.map((chart) => (
        <section
          key={chart.id}
          aria-labelledby={chart.id}
          className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-3"
        >
          <div>
            <h3 id={chart.id} className="text-base font-semibold text-[#F1F5F9]">
              {chart.title}
            </h3>
            <p className="text-xs text-[#94A3B8] mt-0.5">{chart.subtitle}</p>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chart.data}
                margin={{ top: 10, right: 12, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#253349" vertical={false} />
                <XAxis
                  dataKey="condition"
                  tick={{ fill: "#94A3B8", fontSize: 12 }}
                  axisLine={{ stroke: "#253349" }}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 100]}
                  tickFormatter={(val) => `${val}%`}
                  tick={{ fill: "#94A3B8", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: "rgba(37, 51, 73, 0.35)" }}
                  contentStyle={{
                    backgroundColor: "#0B1220",
                    borderColor: "#253349",
                    borderRadius: "8px",
                    color: "#F1F5F9",
                    fontSize: "12px",
                  }}
                  formatter={(value: unknown, name: string) => [
                    typeof value === "number" ? `${value.toFixed(2)}%` : "—",
                    name,
                  ]}
                  labelFormatter={(_, payload) =>
                    payload?.[0]?.payload?.fullCondition ?? ""
                  }
                />
                <Legend
                  wrapperStyle={{ fontSize: "12px", color: "#94A3B8", paddingTop: "8px" }}
                />
                <Bar
                  dataKey="runA"
                  name={`A: ${runA.id}`}
                  fill="#2DD4BF"
                  radius={[4, 4, 0, 0]}
                  maxBarSize={36}
                />
                {showB && runB && (
                  <Bar
                    dataKey="runB"
                    name={`B: ${runB.id}`}
                    fill="#38BDF8"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                  />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      ))}
    </div>
  );
}
