/** Media capture, image scaling, and error-mapping helpers for DemoPage. */

import type { DemoLifecycleStatus } from "../types/fer";

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

export function mapInferenceError(
  err: unknown,
  aborted: boolean,
  sourceLabel: "live" | "image" = "live"
): { status: DemoLifecycleStatus; message: string } {
  const msg = err instanceof Error ? err.message : "";
  if (msg === "MISSING_CHECKPOINT") {
    return {
      status: "missing_checkpoint",
      message: "Thiếu tệp trọng số (.pth) cho mô hình đã chọn.",
    };
  }
  if (msg === "PAYLOAD_TOO_LARGE") {
    return {
      status: "invalid_image",
      message: "Ảnh vượt quá giới hạn 8 MB của API. Hãy chọn ảnh dung lượng nhỏ hơn.",
    };
  }
  if (msg === "INVALID_IMAGE") {
    return {
      status: "invalid_image",
      message:
        sourceLabel === "image"
          ? "Không đọc được ảnh tải lên. Hãy chọn ảnh JPG/PNG khác."
          : "Không đọc được khung hình. Hãy thử khung hình hoặc video khác.",
    };
  }
  return {
    status: "service_disconnected",
    message: aborted
      ? "API chưa trả kết quả sau 20 giây."
      : "Yêu cầu suy luận thất bại. Kiểm tra dịch vụ Python.",
  };
}

export function captureScaledFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  maxWidth = 640,
  quality = 0.8
): string {
  const scale = Math.min(1, maxWidth / Math.max(1, video.videoWidth));
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("INVALID_IMAGE");
  }
  try {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", quality);
  } catch {
    throw new Error("INVALID_IMAGE");
  }
}

export function loadScaledImageDataUrl(
  file: File,
  maxDim = 960
): Promise<{ dataUrl: string; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== "string") {
        reject(new Error("INVALID_IMAGE"));
        return;
      }
      const rawDataUrl = reader.result;
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(
          1,
          maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1)
        );
        const width = Math.max(1, Math.round(img.naturalWidth * scale));
        const height = Math.max(1, Math.round(img.naturalHeight * scale));
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve({ dataUrl: rawDataUrl, width: img.naturalWidth, height: img.naturalHeight });
          return;
        }
        ctx.drawImage(img, 0, 0, width, height);
        resolve({ dataUrl: canvas.toDataURL("image/jpeg", 0.9), width, height });
      };
      img.onerror = () => reject(new Error("INVALID_IMAGE"));
      img.src = rawDataUrl;
    };
    reader.onerror = () => reject(new Error("INVALID_IMAGE"));
    reader.readAsDataURL(file);
  });
}
