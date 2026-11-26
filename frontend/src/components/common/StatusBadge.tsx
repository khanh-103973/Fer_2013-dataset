import { AlertTriangle, CheckCircle2, Info, WifiOff } from "lucide-react";

export type BadgeTone = "teal" | "amber" | "red" | "neutral";

interface StatusBadgeProps {
  tone: BadgeTone;
  label: string;
  title?: string;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  teal: "border-[#2DD4BF]/40 bg-[#2DD4BF]/10 text-[#2DD4BF]",
  amber: "border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]",
  red: "border-[#EF4444]/40 bg-[#EF4444]/10 text-[#F87171]",
  neutral: "border-[#253349] bg-[#17253B] text-[#94A3B8]",
};

export function StatusBadge({ tone, label, title }: StatusBadgeProps) {
  const Icon =
    tone === "teal"
      ? CheckCircle2
      : tone === "amber"
        ? AlertTriangle
        : tone === "red"
          ? AlertTriangle
          : Info;

  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium whitespace-nowrap ${TONE_CLASSES[tone]}`}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function ServiceConnectionPill({
  mode,
}: {
  mode: "connected" | "disconnected" | "demo";
}) {
  if (mode === "connected") {
    return <StatusBadge tone="teal" label="Đã kết nối mô hình" />;
  }
  if (mode === "demo") {
    return <StatusBadge tone="amber" label="Dữ liệu minh họa" />;
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-[#253349] bg-[#17253B] px-2.5 py-1 text-xs font-medium text-[#94A3B8] whitespace-nowrap">
      <WifiOff className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
      <span>Chưa kết nối mô hình</span>
    </span>
  );
}
