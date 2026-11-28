import { lazy, Suspense, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { DemoPage } from "./pages/DemoPage";

const ResultsPage = lazy(() =>
  import("./pages/ResultsPage").then((m) => ({ default: m.ResultsPage }))
);
const MethodsPage = lazy(() =>
  import("./pages/MethodsPage").then((m) => ({ default: m.MethodsPage }))
);

function RouteLoadingFallback() {
  return (
    <div className="rounded-xl border border-[#253349] bg-[#111C2E] p-8 text-center text-sm text-[#94A3B8]">
      Đang tải giao diện...
    </div>
  );
}

export function App() {
  const [demoMode, setDemoMode] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    return new URLSearchParams(window.location.search).get("demo") === "1";
  });

  return (
    <BrowserRouter>
      <AppShell demoMode={demoMode} onToggleDemoMode={setDemoMode}>
        <Suspense fallback={<RouteLoadingFallback />}>
          <Routes>
            <Route path="/" element={<DemoPage demoMode={demoMode} />} />
            <Route
              path="/ket-qua"
              element={
                <ResultsPage
                  demoMode={demoMode}
                  onEnableDemoMode={() => setDemoMode(true)}
                />
              }
            />
            <Route path="/phuong-phap" element={<MethodsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </AppShell>
    </BrowserRouter>
  );
}

export default App;
