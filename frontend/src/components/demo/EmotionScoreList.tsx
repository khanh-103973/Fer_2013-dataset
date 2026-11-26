import { useState } from "react";
import { HelpCircle, ScanFace, Users } from "lucide-react";
import {
  DEFAULT_EMOTION_ORDER,
  getEmotionColor,
  getEmotionViLabel,
} from "../../constants/emotions";
import type { FacePrediction } from "../../types/fer";
import { StatusBadge } from "../common/StatusBadge";

interface EmotionScoreListProps {
  labels: string[];
  faces: FacePrediction[];
  selectedFaceId: number | null;
  onSelectFace: (faceId: number) => void;
  emotionThreshold: number;
  isActiveSource: boolean;
  serviceConnected: boolean;
  originLabel: string;
}

export function EmotionScoreList({
  labels,
  faces,
  selectedFaceId,
  onSelectFace,
  emotionThreshold,
  isActiveSource,
  serviceConnected,
  originLabel,
}: EmotionScoreListProps) {
  const [showTooltip, setShowTooltip] = useState(false);

  const orderedLabels = labels.length > 0 ? labels : [...DEFAULT_EMOTION_ORDER];
  const activeFace =
    faces.find((f) => f.id === selectedFaceId) ?? (faces.length > 0 ? faces[0] : null);

  return (
    <section
      aria-labelledby="prediction-card-title"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2 id="prediction-card-title" className="text-base font-semibold text-[#F1F5F9]">
            Kết quả dự đoán
          </h2>
          <p className="text-xs text-[#94A3B8] mt-0.5">
            Nguồn: {originLabel}
          </p>
        </div>

        <div className="relative">
          <button
            type="button"
            onClick={() => setShowTooltip((prev) => !prev)}
            onBlur={() => setShowTooltip(false)}
            aria-label="Giải thích điểm mô hình"
            aria-expanded={showTooltip}
            className="inline-flex items-center gap-1 rounded-md border border-[#253349] bg-[#0B1220] px-2 py-1 text-xs text-[#94A3B8] hover:text-[#F1F5F9]"
          >
            <span>Điểm mô hình</span>
            <HelpCircle className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
          </button>

          {showTooltip && (
            <div
              role="tooltip"
              className="absolute right-0 top-full z-20 mt-2 w-64 rounded-lg border border-[#253349] bg-[#0B1220] p-3 text-xs leading-relaxed text-[#F1F5F9] shadow-xl"
            >
              Điểm mô hình là đầu ra softmax của 7 lớp biểu cảm. Giá trị này{" "}
              <strong className="text-[#F59E0B]">chưa được hiệu chỉnh</strong>, không phải xác suất dự đoán chắc chắn đúng.
            </div>
          )}
        </div>
      </div>

      {/* Multi-face selector */}
      {faces.length > 1 && (
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Chọn khuôn mặt">
          <span className="inline-flex items-center gap-1 text-xs text-[#94A3B8] mr-1">
            <Users className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>Chọn:</span>
          </span>
          {faces.map((face, idx) => {
            const selected = activeFace?.id === face.id;
            return (
              <button
                key={face.id}
                type="button"
                onClick={() => onSelectFace(face.id)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  selected
                    ? "border-[#2DD4BF] bg-[#2DD4BF]/15 text-[#2DD4BF]"
                    : "border-[#253349] bg-[#0B1220] text-[#94A3B8] hover:text-[#F1F5F9]"
                }`}
              >
                Khuôn mặt {idx + 1}
              </button>
            );
          })}
        </div>
      )}

      {/* Active prediction headline or empty state */}
      {activeFace ? (
        <div className="space-y-4">
          <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3.5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-xs text-[#94A3B8]">Nhãn dẫn đầu</div>
                <div
                  className={`mt-0.5 text-xl font-semibold ${
                    activeFace.uncertain ? "text-[#F59E0B]" : "text-[#F1F5F9]"
                  }`}
                >
                  {activeFace.uncertain
                    ? "Chưa chắc"
                    : getEmotionViLabel(activeFace.topLabel)}
                </div>
              </div>

              <div className="text-right">
                <div className="text-xs text-[#94A3B8]">Điểm mô hình</div>
                <div className="mt-0.5 text-xl font-semibold tabular-nums text-[#F1F5F9]">
                  {(activeFace.topScore * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            {activeFace.uncertain && (
              <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-[#253349] pt-2 text-xs text-[#F59E0B]">
                <span>
                  Thấp hơn ngưỡng {(emotionThreshold * 100).toFixed(0)}% (ứng viên cao nhất:{" "}
                  {getEmotionViLabel(activeFace.topLabel)})
                </span>
                <StatusBadge tone="amber" label="Chưa chắc" />
              </div>
            )}
          </div>

          {/* 7-class horizontal bars */}
          <div className="space-y-2.5" aria-label="Phân bố điểm 7 biểu cảm">
            {orderedLabels.map((label, idx) => {
              const score = activeFace.probabilities[idx] ?? 0;
              const pct = Math.max(0, Math.min(100, score * 100));
              const isTop = label.toLowerCase() === activeFace.topLabel.toLowerCase();
              const barColor =
                isTop && activeFace.uncertain ? "#F59E0B" : getEmotionColor(label);

              return (
                <div key={label} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span
                      className={
                        isTop ? "font-semibold text-[#F1F5F9]" : "text-[#94A3B8]"
                      }
                    >
                      {getEmotionViLabel(label)}
                    </span>
                    <span className="tabular-nums font-medium text-[#F1F5F9]">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[#0B1220]">
                    <div
                      className="h-full rounded-full transition-[width] duration-150"
                      style={{ width: `${pct}%`, backgroundColor: barColor }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="rounded-lg border border-dashed border-[#253349] bg-[#0B1220]/70 p-5 text-center space-y-2">
          <ScanFace
            className="mx-auto h-7 w-7 text-[#94A3B8]"
            strokeWidth={1.5}
            aria-hidden="true"
          />
          <div className="text-sm font-medium text-[#F1F5F9]">
            {!serviceConnected
              ? "Chưa có dữ liệu suy luận"
              : isActiveSource
                ? "Không phát hiện khuôn mặt"
                : "Chưa bắt đầu nhận diện"}
          </div>
          <p className="text-xs text-[#94A3B8]">
            {!serviceConnected
              ? "Kết nối dịch vụ suy luận hoặc bật Chế độ minh họa để xem phân bố 7 lớp biểu cảm."
              : isActiveSource
                ? "Đã xóa kết quả cũ. Đưa khuôn mặt vào vùng camera rõ sáng hơn hoặc kiểm tra góc nhìn."
                : "Bật camera hoặc phát video ở khung bên trái để xem điểm dự đoán theo thời gian thực."}
          </p>
        </div>
      )}
    </section>
  );
}
