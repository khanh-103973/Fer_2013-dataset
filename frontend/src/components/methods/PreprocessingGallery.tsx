import { useState } from "react";
import { Image as ImageIcon } from "lucide-react";
import { StatusBadge } from "../common/StatusBadge";

interface PreprocessingFigure {
  id: string;
  label: string;
  sourceName: string;
  sourceOrigin: string;
  transforms: string[];
  note: string;
  imageUrl: string;
}

const PREPROCESSING_FIGURES: PreprocessingFigure[] = [
  {
    id: "fer_32307",
    label: "FER-2013 · Vui vẻ (32307)",
    sourceName: "data/test/happy/32307.png",
    sourceOrigin: "Ảnh gốc từ tập Test FER-2013",
    transforms: [
      "Trước xử lý (RGB)",
      "RGB Histogram",
      "HSV Histogram (V)",
      "HSV CLAHE (V)",
      "LAB CLAHE (L)",
    ],
    note: "So sánh trên cùng một ảnh nguồn dưới 3 biến đổi ánh sáng mô phỏng (Thiếu sáng ×0,45 · Quá sáng ×1,65 · Bóng che nửa trái ×0,35), không bật Dynamic Gamma.",
    imageUrl: "/reports/figures/compare_rgb_hsv_lab_32307_no_gamma.png",
  },
  {
    id: "fer_32613",
    label: "FER-2013 · Buồn (32613)",
    sourceName: "data/test/sad/32613.png",
    sourceOrigin: "Ảnh gốc từ tập Test FER-2013",
    transforms: [
      "Trước xử lý (RGB)",
      "RGB Histogram",
      "HSV Histogram (V)",
      "HSV CLAHE (V)",
      "LAB CLAHE (L)",
    ],
    note: "Quan sát hiệu quả kéo giãn tương phản trong điều kiện thiếu sáng và bóng che một bên mặt trên mẫu lớp Buồn, không bật Dynamic Gamma.",
    imageUrl: "/reports/figures/compare_rgb_hsv_lab_32613_no_gamma.png",
  },
  {
    id: "fer_32643",
    label: "FER-2013 · Tức giận (32643)",
    sourceName: "data/test/angry/32643.png",
    sourceOrigin: "Ảnh gốc từ tập Test FER-2013",
    transforms: [
      "Trước xử lý (RGB)",
      "RGB Histogram",
      "HSV Histogram (V)",
      "HSV CLAHE (V)",
      "LAB CLAHE (L)",
    ],
    note: "Thấy rõ hiện tượng cắt ngưỡng bão hòa ở vùng quá sáng và cách CLAHE cục bộ giữ chi tiết vùng tối tốt hơn trên mẫu Tức giận.",
    imageUrl: "/reports/figures/compare_rgb_hsv_lab_32643_no_gamma.png",
  },
  {
    id: "webcam_happy",
    label: "Webcam màu thực tế",
    sourceName: "reports/webcam/03_happy_49-2pct_36-3fps.png",
    sourceOrigin: "Ảnh màu chụp từ demo Webcam",
    transforms: [
      "Trước xử lý (RGB)",
      "RGB Histogram",
      "HSV Histogram (V)",
      "HSV CLAHE (V)",
      "LAB CLAHE (L)",
    ],
    note: "Trên ảnh màu thực tế, RGB Histogram cân bằng từng kênh màu dễ gây ám màu nền/da; trong khi HSV Histogram (V) và LAB CLAHE (L) chỉ tác động lên kênh độ sáng.",
    imageUrl: "/reports/figures/compare_rgb_hsv_lab_03_happy_49-2pct_36-3fps_no_gamma.png",
  },
  {
    id: "hist_32307",
    label: "Histogram kênh L (LAB)",
    sourceName: "data/test/happy/32307.png",
    sourceOrigin: "Ảnh gốc từ tập Test FER-2013",
    transforms: ["Trước xử lý", "Sau LAB CLAHE (lưới 8×8, clipLimit=2.0)"],
    note: "So sánh phân bố cường độ kênh L (0–255) trước và sau CLAHE dưới Thiếu sáng, Quá sáng và Bóng che.",
    imageUrl: "/reports/figures/histogram_32307_clahe.png",
  },
];

export function PreprocessingGallery() {
  const [selectedId, setSelectedId] = useState<string>(PREPROCESSING_FIGURES[0].id);
  const [imgFailed, setImgFailed] = useState<Record<string, boolean>>({});

  const active =
    PREPROCESSING_FIGURES.find((item) => item.id === selectedId) ??
    PREPROCESSING_FIGURES[0];

  return (
    <section
      aria-labelledby="preprocessing-gallery-title"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <ImageIcon
              className="h-4 w-4 text-[#2DD4BF]"
              strokeWidth={1.75}
              aria-hidden="true"
            />
            <h2
              id="preprocessing-gallery-title"
              className="text-base font-semibold text-[#F1F5F9]"
            >
              Minh họa trước / sau tiền xử lý trên cùng ảnh nguồn
            </h2>
          </div>
          <p className="mt-1 text-xs text-[#94A3B8]">
            Xuất trực tiếp từ{" "}
            <code className="font-mono text-[#F1F5F9]">src/plot_clahe.py</code>{" "}
            trong thư mục{" "}
            <code className="font-mono text-[#F1F5F9]">reports/figures/</code>.
          </p>
        </div>
        <StatusBadge tone="teal" label="Báo cáo thực nghiệm" />
      </div>

      {/* Source selector */}
      <div
        role="tablist"
        aria-label="Chọn mẫu ảnh so sánh tiền xử lý"
        className="flex flex-wrap gap-2"
      >
        {PREPROCESSING_FIGURES.map((fig) => {
          const isSelected = fig.id === active.id;
          return (
            <button
              key={fig.id}
              type="button"
              role="tab"
              aria-selected={isSelected}
              onClick={() => setSelectedId(fig.id)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                isSelected
                  ? "border-[#2DD4BF] bg-[#2DD4BF]/15 text-[#2DD4BF]"
                  : "border-[#253349] bg-[#0B1220] text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              {fig.label}
            </button>
          );
        })}
      </div>

      {/* Metadata strip */}
      <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3.5 text-xs space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="text-[#94A3B8]">Ảnh nguồn: </span>
            <code className="font-mono text-[#F1F5F9]">{active.sourceName}</code>
            <span className="text-[#94A3B8]"> ({active.sourceOrigin})</span>
          </div>
          <span className="text-[#94A3B8]">Dynamic Gamma: Tắt</span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[#94A3B8]">Phép xử lý áp dụng:</span>
          {active.transforms.map((t) => (
            <span
              key={t}
              className="rounded border border-[#253349] bg-[#111C2E] px-2 py-0.5 text-[11px] font-medium text-[#F1F5F9]"
            >
              {t}
            </span>
          ))}
        </div>

        <p className="text-[#94A3B8] leading-relaxed">{active.note}</p>
      </div>

      {/* Comparison image */}
      {!imgFailed[active.id] ? (
        <div className="overflow-hidden rounded-xl border border-[#253349] bg-white p-2">
          <img
            src={active.imageUrl}
            alt={`So sánh tiền xử lý trên ${active.sourceName}`}
            onError={() =>
              setImgFailed((prev) => ({ ...prev, [active.id]: true }))
            }
            className="mx-auto max-h-[540px] w-auto object-contain"
          />
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-[#253349] bg-[#0B1220] p-6 text-center text-xs text-[#94A3B8]">
          Chưa tìm thấy tệp hình tại{" "}
          <code className="font-mono text-[#F1F5F9]">{active.imageUrl}</code>.
          Hãy chạy <code className="font-mono text-[#2DD4BF]">npm run sync-reports</code> trong{" "}
          <code className="font-mono text-[#F1F5F9]">frontend/</code>.
        </div>
      )}
    </section>
  );
}
