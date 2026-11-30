import {
  ArrowDown,
  ArrowRight,
  Camera,
  Cpu,
  ListChecks,
  ScanFace,
  Sliders,
} from "lucide-react";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Webcam, video hoặc ảnh tĩnh",
    detail: "Đọc từng khung hình đầu vào từ webcam, tệp video cục bộ hoặc ảnh tĩnh JPG/PNG.",
    icon: Camera,
  },
  {
    step: "02",
    title: "MediaPipe phát hiện & cắt khuôn mặt",
    detail: "Trích xuất vùng khuôn mặt (ROI), tách riêng ngưỡng phát hiện khuôn mặt.",
    icon: ScanFace,
  },
  {
    step: "03",
    title: "Tiền xử lý theo checkpoint",
    detail: "Chuyển xám (nếu cấu hình), Dynamic Gamma và cân bằng sáng (LAB CLAHE / HSV Histogram / RGB), resize & chuẩn hóa.",
    icon: Sliders,
  },
  {
    step: "04",
    title: "CNN tự thiết kế hoặc ResNet-50",
    detail: "Hai kiến trúc huấn luyện từ đầu (khởi tạo ngẫu nhiên), tùy chọn TTA lật ngang.",
    icon: Cpu,
  },
  {
    step: "05",
    title: "Điểm của 7 lớp biểu cảm",
    detail: "Softmax 7 lớp; dưới ngưỡng (mặc định 45%) gán nhãn Chưa chắc.",
    icon: ListChecks,
  },
] as const;

export function PipelineDiagram() {
  return (
    <section
      aria-labelledby="pipeline-title"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="pipeline-title" className="text-base font-semibold text-[#F1F5F9]">
            Sơ đồ quy trình xử lý (Pipeline)
          </h2>
          <p className="text-xs text-[#94A3B8] mt-0.5">
            Thứ tự xử lý thực tế trong mã nguồn suy luận (xếp dọc tự động trên màn hình nhỏ).
          </p>
        </div>
      </div>

      <ol className="flex flex-col gap-3 lg:flex-row lg:items-stretch lg:gap-2">
        {PIPELINE_STEPS.map((item, index) => {
          const Icon = item.icon;
          const isLast = index === PIPELINE_STEPS.length - 1;
          return (
            <li
              key={item.step}
              className="flex flex-col items-stretch gap-2 lg:flex-1 lg:flex-row lg:items-center"
            >
              <div className="flex flex-1 flex-col justify-between rounded-xl border border-[#253349] bg-[#0B1220] p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-[#2DD4BF]">
                    {item.step}
                  </span>
                  <Icon
                    className="h-4 w-4 text-[#2DD4BF]"
                    strokeWidth={1.75}
                    aria-hidden="true"
                  />
                </div>
                <div className="mt-3">
                  <h3 className="text-sm font-semibold text-[#F1F5F9]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#94A3B8]">
                    {item.detail}
                  </p>
                </div>
              </div>

              {!isLast && (
                <div className="flex items-center justify-center text-[#94A3B8] py-0.5 lg:px-0.5">
                  <ArrowDown
                    className="h-4 w-4 lg:hidden"
                    strokeWidth={1.75}
                    aria-hidden="true"
                  />
                  <ArrowRight
                    className="hidden h-4 w-4 lg:block"
                    strokeWidth={1.75}
                    aria-hidden="true"
                  />
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
