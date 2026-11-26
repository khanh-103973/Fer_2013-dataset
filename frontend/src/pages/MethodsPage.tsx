import { BookOpen, Cpu, SunMedium } from "lucide-react";
import { PipelineDiagram } from "../components/methods/PipelineDiagram";

const METHOD_SECTIONS = [
  {
    id: "lighting-preprocessing",
    title: "Tiền xử lý ánh sáng",
    icon: SunMedium,
    points: [
      "Ảnh khuôn mặt cắt ra có thể chuyển sang mức xám (3 kênh) khi cấu hình khớp dữ liệu FER2013.",
      "Nếu checkpoint bật Dynamic Gamma: tự động tính hệ số gamma từ độ sáng trung bình để kéo vùng quá tối hoặc cháy sáng về mức cân bằng.",
      "Nếu checkpoint bật CLAHE: chuyển sang không gian màu LAB và cân bằng tương phản cục bộ trên kênh độ sáng L (Luminance), giữ nguyên thông tin sắc độ.",
      "Sau cùng, ảnh được resize về kích thước huấn luyện (mặc định 224 × 224) và chuẩn hóa mean/std trước khi đưa vào mô hình.",
    ],
  },
  {
    id: "training-and-eval",
    title: "Huấn luyện và đánh giá",
    icon: Cpu,
    points: [
      "Cả CNN tự thiết kế (4 khối tích chập) và ResNet-50 đều được huấn luyện từ đầu với trọng số khởi tạo ngẫu nhiên (không dùng trọng số ImageNet pretrained).",
      "Trong lúc huấn luyện, augmentation mô phỏng ánh sáng bất lợi (RandomBrightnessContrast, RandomShadow, ColorJitter, CoarseDropout) được áp dụng theo cấu hình.",
      "Đánh giá chuẩn hóa với 4 điều kiện trên tập ảnh cố định: Ảnh gốc (clean), Thiếu sáng (×0,45), Quá sáng (×1,65) và Bóng đổ (nửa trái ×0,35).",
      "Biến đổi tổng hợp giúp đo độ bền tương đối trên bộ kiểm thử, không thay thế hoàn toàn thử nghiệm trực tiếp qua webcam dưới ánh sáng thực tế.",
    ],
  },
  {
    id: "reading-results",
    title: "Cách đọc kết quả",
    icon: BookOpen,
    points: [
      "Accuracy đo tỷ lệ dự đoán đúng trên toàn bộ tập mẫu; tuy nhiên có thể bị chi phối bởi các lớp nhiều ảnh như Vui vẻ hoặc Trung tính.",
      "Macro-F1 tính trung bình cộng F1 của cả 7 lớp (kể cả lớp ít mẫu như Ghê tởm), phản ánh công bằng hơn chất lượng phân loại trên từng biểu cảm.",
      "Nhãn “Chưa chắc” xuất hiện khi điểm softmax lớn nhất thấp hơn ngưỡng (mặc định 45%), nhắc người xem đây là dự đoán biểu cảm quan sát được trên khuôn mặt và điểm mô hình chưa được hiệu chỉnh.",
    ],
  },
] as const;

export function MethodsPage() {
  return (
    <div className="space-y-5">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-[#F1F5F9]">
          Phương pháp thực nghiệm
        </h1>
        <p className="mt-1 text-sm text-[#94A3B8]">
          Quy trình phát hiện khuôn mặt, chuẩn hóa chiếu sáng và thiết kế huấn luyện từ đầu
        </p>
      </header>

      <PipelineDiagram />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {METHOD_SECTIONS.map((section) => {
          const Icon = section.icon;
          return (
            <section
              key={section.id}
              aria-labelledby={section.id}
              className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-3"
            >
              <div className="flex items-center gap-2">
                <Icon
                  className="h-4 w-4 text-[#2DD4BF]"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <h2
                  id={section.id}
                  className="text-base font-semibold text-[#F1F5F9]"
                >
                  {section.title}
                </h2>
              </div>

              <ul className="space-y-2.5 text-sm leading-relaxed text-[#94A3B8]">
                {section.points.map((point, idx) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span
                      className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[#2DD4BF]"
                      aria-hidden="true"
                    />
                    <span>{point}</span>
                  </li>
                ))}
              </ul>
            </section>
          );
        })}
      </div>

      {/* Preprocessing stage reference table (since no real processed before/after images are stored in repo) */}
      <section className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-3">
        <h2 className="text-base font-semibold text-[#F1F5F9]">
          Tham số biến đổi ánh sáng mô phỏng trong `src/evaluate.py`
        </h2>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3.5">
            <div className="font-semibold text-[#F1F5F9]">Ảnh gốc (`clean`)</div>
            <p className="mt-1 text-[#94A3B8]">
              Giữ nguyên ảnh đầu vào trước khi qua Dynamic Gamma / CLAHE.
            </p>
          </div>
          <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3.5">
            <div className="font-semibold text-[#F1F5F9]">Thiếu sáng (`dark`)</div>
            <p className="mt-1 text-[#94A3B8]">
              Nhân toàn bộ điểm ảnh với <span className="tabular-nums text-[#F1F5F9]">0,45</span> trước tiền xử lý.
            </p>
          </div>
          <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3.5">
            <div className="font-semibold text-[#F1F5F9]">Quá sáng (`bright`)</div>
            <p className="mt-1 text-[#94A3B8]">
              Nhân điểm ảnh với <span className="tabular-nums text-[#F1F5F9]">1,65</span> và cắt về [0, 255].
            </p>
          </div>
          <div className="rounded-lg border border-[#253349] bg-[#0B1220] p-3.5">
            <div className="font-semibold text-[#F1F5F9]">Bóng đổ (`shadow`)</div>
            <p className="mt-1 text-[#94A3B8]">
              Nhân nửa trái khung hình với <span className="tabular-nums text-[#F1F5F9]">0,35</span> để tạo đổ bóng một bên mặt.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
