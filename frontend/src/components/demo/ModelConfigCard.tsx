import { Cpu, SlidersHorizontal } from "lucide-react";
import { formatPreprocessModeLabel } from "../../adapters/inferenceAdapter";
import type { InferenceCapabilities, ModelArch } from "../../types/fer";
import { StatusBadge } from "../common/StatusBadge";

interface ModelConfigCardProps {
  capabilities: InferenceCapabilities;
  selectedModel: ModelArch;
  onSelectModel: (arch: ModelArch) => void;
  tta: boolean;
  onChangeTta: (next: boolean) => void;
  emotionThreshold: number;
  onChangeEmotionThreshold: (next: number) => void;
  smoothingAlpha: number;
  onChangeSmoothingAlpha: (next: number) => void;
  minConfidence: number;
  onChangeMinConfidence: (next: number) => void;
}

export function ModelConfigCard({
  capabilities,
  selectedModel,
  onSelectModel,
  tta,
  onChangeTta,
  emotionThreshold,
  onChangeEmotionThreshold,
  smoothingAlpha,
  onChangeSmoothingAlpha,
  minConfidence,
  onChangeMinConfidence,
}: ModelConfigCardProps) {
  const activeMeta = capabilities.models[selectedModel];
  const canEditInferenceOptions = capabilities.connected;

  return (
    <section
      aria-labelledby="model-config-title"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-[#2DD4BF]" strokeWidth={1.75} aria-hidden="true" />
          <h2 id="model-config-title" className="text-base font-semibold text-[#F1F5F9]">
            Cấu hình mô hình
          </h2>
        </div>
        {capabilities.device && (
          <span className="text-xs text-[#94A3B8]">{capabilities.device}</span>
        )}
      </div>

      {/* Model selector */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-1" role="radiogroup" aria-label="Chọn kiến trúc mô hình">
        {(["cnn", "resnet50"] as ModelArch[]).map((arch) => {
          const info = capabilities.models[arch];
          const isSelected = selectedModel === arch;
          const badgeTone = !capabilities.connected
            ? "neutral"
            : info.available
              ? "teal"
              : "red";
          const badgeLabel = !capabilities.connected
            ? "Chưa kiểm tra"
            : info.available
              ? "Khả dụng"
              : "Thiếu checkpoint";

          return (
            <button
              key={arch}
              type="button"
              role="radio"
              aria-checked={isSelected}
              onClick={() => onSelectModel(arch)}
              className={`flex flex-col gap-1.5 rounded-lg border p-3 text-left transition-colors ${
                isSelected
                  ? "border-[#2DD4BF] bg-[#2DD4BF]/10"
                  : "border-[#253349] bg-[#0B1220] hover:border-[#364966]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-[#F1F5F9]">
                  {info.label}
                </span>
                <StatusBadge tone={badgeTone} label={badgeLabel} />
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[#94A3B8]">
                <span>
                  Khởi tạo:{" "}
                  {info.initialization === "random"
                    ? "Ngẫu nhiên (từ đầu)"
                    : info.initialization === "legacy/unspecified"
                      ? "Checkpoint cũ (khác nguồn)"
                      : info.initialization}
                </span>
                {info.sha256 && (
                  <span className="font-mono text-[11px]">
                    SHA: {info.sha256.slice(0, 8)}
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Advanced options */}
      <div className="border-t border-[#253349] pt-4 space-y-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#94A3B8]">
            <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>Tùy chọn nâng cao</span>
          </div>
          {!canEditInferenceOptions && (
            <span className="text-[11px] text-[#94A3B8]">
              Khóa khi chưa nối dịch vụ
            </span>
          )}
        </div>

        {/* Checkpoint preprocessing summary (read from checkpoint config) */}
        <div className="grid grid-cols-2 gap-2 rounded-lg border border-[#253349] bg-[#0B1220] p-3 text-xs">
          <div>
            <div className="text-[#94A3B8]">Tiền xử lý ảnh</div>
            <div className="mt-0.5 font-medium text-[#F1F5F9]">
              {formatPreprocessModeLabel(activeMeta.preprocessing.mode, activeMeta.preprocessing.clahe)}
            </div>
          </div>
          <div>
            <div className="text-[#94A3B8]">Dynamic Gamma</div>
            <div className="mt-0.5 font-medium text-[#F1F5F9]">
              {activeMeta.preprocessing.gamma ? "Bật theo checkpoint" : "Tắt theo checkpoint"}
            </div>
          </div>
          <div>
            <div className="text-[#94A3B8]">Đầu vào màu / xám</div>
            <div className="mt-0.5 font-medium text-[#F1F5F9]">
              {activeMeta.preprocessing.grayscale ? "Ảnh xám (FER2013)" : "Ảnh màu RGB"}
            </div>
          </div>
          <div>
            <div className="text-[#94A3B8]">Kích thước ảnh</div>
            <div className="mt-0.5 font-medium tabular-nums text-[#F1F5F9]">
              {activeMeta.preprocessing.img_size} × {activeMeta.preprocessing.img_size}
            </div>
          </div>
        </div>

        {/* TTA toggle */}
        <div className="flex items-center justify-between gap-3">
          <div>
            <label htmlFor="toggle-tta" className="text-xs font-medium text-[#F1F5F9]">
              TTA (lật ngang trung bình)
            </label>
            <p className="text-[11px] text-[#94A3B8]">
              Chạy 2 lượt mỗi khuôn mặt, giảm FPS.
            </p>
          </div>
          <button
            id="toggle-tta"
            type="button"
            role="switch"
            aria-checked={tta}
            disabled={!canEditInferenceOptions || !capabilities.supportsTta}
            onClick={() => onChangeTta(!tta)}
            className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
              tta
                ? "border-[#2DD4BF] bg-[#2DD4BF]/25"
                : "border-[#253349] bg-[#0B1220]"
            }`}
          >
            <span
              className={`inline-block h-3.5 w-3.5 transform rounded-full transition-transform ${
                tta ? "translate-x-4 bg-[#2DD4BF]" : "translate-x-0.5 bg-[#94A3B8]"
              }`}
            />
          </button>
        </div>

        {/* Emotion threshold */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="slider-emotion-threshold" className="text-[#F1F5F9]">
              Ngưỡng phân loại biểu cảm
            </label>
            <span className="tabular-nums font-medium text-[#2DD4BF]">
              {(emotionThreshold * 100).toFixed(0)}%
            </span>
          </div>
          <input
            id="slider-emotion-threshold"
            type="range"
            min={0.2}
            max={0.85}
            step={0.05}
            value={emotionThreshold}
            disabled={!canEditInferenceOptions || !capabilities.supportsThreshold}
            onChange={(e) => onChangeEmotionThreshold(Number(e.target.value))}
            className="w-full accent-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-45"
          />
          <p className="text-[11px] text-[#94A3B8]">
            Dưới ngưỡng này hiển thị “Chưa chắc” (mặc định CLI: 45%).
          </p>
        </div>

        {/* Smoothing alpha */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="slider-smoothing" className="text-[#F1F5F9]">
              Làm mượt theo khung hình (alpha)
            </label>
            <span className="tabular-nums font-medium text-[#2DD4BF]">
              {smoothingAlpha.toFixed(1).replace(".", ",")}
            </span>
          </div>
          <input
            id="slider-smoothing"
            type="range"
            min={0.1}
            max={1.0}
            step={0.1}
            value={smoothingAlpha}
            disabled={!canEditInferenceOptions || !capabilities.supportsSmoothing}
            onChange={(e) => onChangeSmoothingAlpha(Number(e.target.value))}
            className="w-full accent-[#2DD4BF] disabled:cursor-not-allowed disabled:opacity-45"
          />
          <p className="text-[11px] text-[#94A3B8]">
            Mặc định CLI: 0,4. Đặt 1,0 để tắt làm mượt EMA.
          </p>
        </div>

        {/* Separate Face detection confidence threshold */}
        <div className="space-y-1.5 border-t border-[#253349] pt-3">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="slider-face-confidence" className="text-[#F1F5F9]">
              Ngưỡng phát hiện khuôn mặt (MediaPipe)
            </label>
            <span className="tabular-nums font-medium text-[#38BDF8]">
              {(minConfidence * 100).toFixed(0)}%
            </span>
          </div>
          <input
            id="slider-face-confidence"
            type="range"
            min={0.3}
            max={0.9}
            step={0.05}
            value={minConfidence}
            disabled={!canEditInferenceOptions || !capabilities.supportsMinConfidence}
            onChange={(e) => onChangeMinConfidence(Number(e.target.value))}
            className="w-full accent-[#38BDF8] disabled:cursor-not-allowed disabled:opacity-45"
          />
          <p className="text-[11px] text-[#94A3B8]">
            Tách riêng với ngưỡng phân loại biểu cảm (mặc định: 60%).
          </p>
        </div>
      </div>
    </section>
  );
}
