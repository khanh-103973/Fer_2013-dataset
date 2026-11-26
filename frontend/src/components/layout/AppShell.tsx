import { type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { BarChart3, Camera, FlaskConical, GitBranch } from "lucide-react";

interface AppShellProps {
  children: ReactNode;
  demoMode: boolean;
  onToggleDemoMode: (enabled: boolean) => void;
}

const NAV_ITEMS = [
  { to: "/", label: "Demo trực tiếp", mobileLabel: "Demo", icon: Camera },
  { to: "/ket-qua", label: "Kết quả thực nghiệm", mobileLabel: "Kết quả", icon: BarChart3 },
  { to: "/phuong-phap", label: "Phương pháp", mobileLabel: "Phương pháp", icon: GitBranch },
] as const;

export function AppShell({
  children,
  demoMode,
  onToggleDemoMode,
}: AppShellProps) {
  return (
    <div className="min-h-screen bg-[#0B1220] text-[#F1F5F9] lg:flex">
      {/* Desktop Sidebar (224px) */}
      <aside className="hidden lg:flex lg:w-56 lg:shrink-0 lg:flex-col lg:border-r lg:border-[#253349] lg:bg-[#111C2E]">
        <div className="border-b border-[#253349] px-5 py-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#2DD4BF]/40 bg-[#2DD4BF]/10 text-[#2DD4BF]">
              <FlaskConical className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-[#F1F5F9]">
                FER Lab
              </div>
              <div className="text-[11px] text-[#94A3B8]">
                Ánh sáng phức tạp
              </div>
            </div>
          </div>
        </div>

        <nav aria-label="Điều hướng chính" className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-[#2DD4BF]/12 text-[#2DD4BF] border border-[#2DD4BF]/30"
                    : "text-[#94A3B8] hover:bg-[#17253B] hover:text-[#F1F5F9] border border-transparent"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-[#253349] p-4 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">
              Chế độ minh họa
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={demoMode}
              aria-label="Bật hoặc tắt chế độ dữ liệu minh họa"
              onClick={() => onToggleDemoMode(!demoMode)}
              className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors ${
                demoMode
                  ? "border-[#F59E0B] bg-[#F59E0B]/25"
                  : "border-[#253349] bg-[#0B1220]"
              }`}
            >
              <span
                className={`inline-block h-3.5 w-3.5 transform rounded-full transition-transform ${
                  demoMode
                    ? "translate-x-4 bg-[#F59E0B]"
                    : "translate-x-0.5 bg-[#94A3B8]"
                }`}
              />
            </button>
          </div>
          <p className="text-[11px] leading-relaxed text-[#94A3B8]">
            {demoMode
              ? "Đang bật cảnh minh họa (fixture) để trình chiếu khi chưa có API/báo cáo."
              : "Đang ưu tiên nguồn suy luận thật và báo cáo từ thư mục reports/."}
          </p>
        </div>
      </aside>

      {/* Tablet & Mobile Compact Top Bar */}
      <header className="sticky top-0 z-30 border-b border-[#253349] bg-[#111C2E]/95 backdrop-blur lg:hidden">
        <div className="flex items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-md border border-[#2DD4BF]/40 bg-[#2DD4BF]/10 text-[#2DD4BF]">
              <FlaskConical className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            </div>
            <span className="text-sm font-semibold text-[#F1F5F9]">FER Lab</span>
          </div>

          <button
            type="button"
            onClick={() => onToggleDemoMode(!demoMode)}
            aria-pressed={demoMode}
            className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              demoMode
                ? "border-[#F59E0B]/50 bg-[#F59E0B]/15 text-[#F59E0B]"
                : "border-[#253349] bg-[#0B1220] text-[#94A3B8]"
            }`}
          >
            {demoMode ? "Minh họa: Bật" : "Minh họa: Tắt"}
          </button>
        </div>

        <nav
          aria-label="Điều hướng di động"
          className="grid grid-cols-3 border-t border-[#253349]"
        >
          {NAV_ITEMS.map(({ to, label, mobileLabel, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                `flex items-center justify-center gap-1.5 px-2 py-2.5 text-xs font-medium transition-colors ${
                  isActive
                    ? "border-b-2 border-[#2DD4BF] bg-[#2DD4BF]/10 text-[#2DD4BF]"
                    : "text-[#94A3B8] hover:text-[#F1F5F9]"
                }`
              }
            >
              <Icon className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
              <span className="sm:hidden">{mobileLabel}</span>
              <span className="hidden sm:inline">{label}</span>
            </NavLink>
          ))}
        </nav>
      </header>

      {/* Main Content */}
      <main className="min-w-0 flex-1 px-4 py-5 sm:px-6 lg:px-8 lg:py-6">
        <div className="mx-auto max-w-[1280px] space-y-5">{children}</div>
      </main>
    </div>
  );
}
