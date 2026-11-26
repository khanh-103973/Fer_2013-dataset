interface MetricCardProps {
  title: string;
  subtitle: string;
  valueA: string;
  labelA: string;
  valueB?: string | null;
  labelB?: string | null;
  deltaText?: string | null;
  deltaPositive?: boolean | null;
}

export function MetricCard({
  title,
  subtitle,
  valueA,
  labelA,
  valueB,
  labelB,
  deltaText,
  deltaPositive,
}: MetricCardProps) {
  return (
    <div className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[#94A3B8]">
            {title}
          </h3>
          <p className="mt-0.5 text-xs text-[#94A3B8]">{subtitle}</p>
        </div>

        {deltaText && (
          <span
            className={`rounded-md border px-2 py-0.5 text-xs font-medium tabular-nums ${
              deltaPositive === true
                ? "border-[#2DD4BF]/40 bg-[#2DD4BF]/10 text-[#2DD4BF]"
                : deltaPositive === false
                  ? "border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]"
                  : "border-[#253349] bg-[#0B1220] text-[#94A3B8]"
            }`}
          >
            {deltaText}
          </span>
        )}
      </div>

      <div className="space-y-2">
        <div className="flex items-baseline justify-between gap-3">
          <span className="truncate text-xs text-[#2DD4BF]" title={labelA}>
            A · {labelA}
          </span>
          <span className="text-2xl font-semibold tabular-nums text-[#F1F5F9]">
            {valueA}
          </span>
        </div>

        {valueB !== undefined && valueB !== null && labelB && (
          <div className="flex items-baseline justify-between gap-3 border-t border-[#253349] pt-2">
            <span className="truncate text-xs text-[#38BDF8]" title={labelB}>
              B · {labelB}
            </span>
            <span className="text-lg font-semibold tabular-nums text-[#F1F5F9]">
              {valueB}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
