import { useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { DemoPage } from "./pages/DemoPage";
import { MethodsPage } from "./pages/MethodsPage";
import { ResultsPage } from "./pages/ResultsPage";

export function App() {
  const [demoMode, setDemoMode] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    return new URLSearchParams(window.location.search).get("demo") === "1";
  });

  return (
    <BrowserRouter>
      <AppShell demoMode={demoMode} onToggleDemoMode={setDemoMode}>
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
      </AppShell>
    </BrowserRouter>
  );
}

export default App;
