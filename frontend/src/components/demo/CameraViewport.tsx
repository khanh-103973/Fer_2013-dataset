import { type ChangeEvent, type RefObject } from "react";
import {
  AlertCircle,
  Camera,
  CameraOff,
  FlipHorizontal2,
  Image as ImageIcon,
  Loader2,
  Pause,
  Play,
  Upload,
  Video,
  WifiOff,
} from "lucide-react";
import type { DemoPresetScene } from "../../data/demoFixtures";
import type { DemoLifecycleStatus, FacePrediction } from "../../types/fer";
import { formatSeconds } from "../../utils/formatters";
import { StatusBadge } from "../common/StatusBadge";
import { FaceOverlayCanvas } from "./FaceOverlayCanvas";
import { IllustrativePortraitScene } from "./IllustrativePortraitScene";

export type InputSourceTab = "webcam" | "video" | "image";

interface CameraViewportProps {
  sourceTab: InputSourceTab;
  onChangeSourceTab: (tab: InputSourceTab) => void;
  demoMode: boolean;
  demoScene: DemoPresetScene;
  onChangeDemoScene: (scene: DemoPresetScene) => void;
  demoStateOverride: DemoLifecycleStatus | null;
  onChangeDemoStateOverride: (status: DemoLifecycleStatus | null) => void;
  lifecycleStatus: DemoLifecycleStatus;
  videoRef: RefObject<HTMLVideoElement | null>;
  cameraActive: boolean;
  mirrored: boolean;
  onToggleMirror: () => void;
  onStartCamera: () => void;
  onStopCamera: () => void;
  videoFileName: string | null;
  videoUrl: string | null;
  videoPlaying: boolean;
  videoCurrentTime: number;
  videoDuration: number;
  onSelectVideoFile: (file: File) => void;
  onToggleVideoPlay: () => void;
  onSeekVideo: (time: number) => void;
  onVideoLoadedMetadata: () => void;
  onVideoTimeUpdate: () => void;
  onVideoEnded: () => void;
  onVideoError: () => void;
  imageFileName: string | null;
  imageUrl: string | null;
  imageAnalyzing?: boolean;
  onSelectImageFile: (file: File) => void;
  onImageError: () => void;
  frameWidth: number;
  frameHeight: number;
  faces: FacePrediction[];
  selectedFaceId: number | null;
  onSelectFace: (faceId: number) => void;
  fps: number | null;
  latencyMs: number | null;
  statusMessage: string;
}

function getStatusBadgeMeta(status: DemoLifecycleStatus): {
  tone: "teal" | "amber" | "red" | "neutral";
  label: string;
} {
  switch (status) {
    case "detecting":
      return { tone: "teal", label: "Đang nhận diện" };
    case "uncertain":
      return { tone: "amber", label: "Chưa chắc" };
    case "no_face_detected":
      return { tone: "neutral", label: "Không phát hiện khuôn mặt" };
    case "loading_model":
      return { tone: "amber", label: "Đang tải mô hình" };
    case "requesting_permission":
      return { tone: "amber", label: "Đang xin quyền" };
    case "permission_denied":
      return { tone: "red", label: "Quyền bị từ chối" };
    case "camera_not_found":
      return { tone: "red", label: "Không tìm thấy camera" };
    case "video_unreadable":
      return { tone: "red", label: "Video không đọc được" };
    case "invalid_image":
      return { tone: "red", label: "Khung hình không hợp lệ" };
    case "missing_checkpoint":
      return { tone: "red", label: "Thiếu checkpoint" };
    case "service_disconnected":
      return { tone: "neutral", label: "Mất kết nối dịch vụ" };
    case "camera_off":
    default:
      return { tone: "neutral", label: "Camera tắt" };
  }
}

export function CameraViewport({
  sourceTab,
  onChangeSourceTab,
  demoMode,
  demoScene,
  onChangeDemoScene,
  demoStateOverride,
  onChangeDemoStateOverride,
  lifecycleStatus,
  videoRef,
  cameraActive,
  mirrored,
  onToggleMirror,
  onStartCamera,
  onStopCamera,
  videoFileName,
  videoUrl,
  videoPlaying,
  videoCurrentTime,
  videoDuration,
  onSelectVideoFile,
  onToggleVideoPlay,
  onSeekVideo,
  onVideoLoadedMetadata,
  onVideoTimeUpdate,
  onVideoEnded,
  onVideoError,
  imageFileName,
  imageUrl,
  imageAnalyzing = false,
  onSelectImageFile,
  onImageError,
  frameWidth,
  frameHeight,
  faces,
  selectedFaceId,
  onSelectFace,
  fps,
  latencyMs,
  statusMessage,
}: CameraViewportProps) {
  const badgeMeta = getStatusBadgeMeta(lifecycleStatus);

  const handleVideoFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onSelectVideoFile(file);
    e.target.value = "";
  };

  const handleImageFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onSelectImageFile(file);
    e.target.value = "";
  };

  const hasVisibleImage = sourceTab === "image" && Boolean(imageUrl) && lifecycleStatus !== "invalid_image";
  const hasVisibleVideo = sourceTab === "video" && Boolean(videoUrl) && lifecycleStatus !== "video_unreadable";

  const showIllustrativeScene =
    demoMode &&
    demoStateOverride !== "camera_off" &&
    demoStateOverride !== "requesting_permission" &&
    demoStateOverride !== "permission_denied" &&
    demoStateOverride !== "camera_not_found" &&
    demoStateOverride !== "video_unreadable" &&
    !cameraActive &&
    !videoUrl &&
    !imageUrl;

  return (
    <section
      aria-label="Khung nguồn hình ảnh và nhận diện"
      className="rounded-xl border border-[#253349] bg-[#111C2E] p-4 sm:p-5 space-y-4"
    >
      {/* Tabs & Primary source actions */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="Nguồn đầu vào"
          className="inline-flex rounded-lg border border-[#253349] bg-[#0B1220] p-1"
        >
          <button
            type="button"
            role="tab"
            aria-selected={sourceTab === "webcam"}
            onClick={() => onChangeSourceTab("webcam")}
            className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
              sourceTab === "webcam"
                ? "bg-[#2DD4BF] text-[#0B1220]"
                : "text-[#94A3B8] hover:text-[#F1F5F9]"
            }`}
          >
            <Camera className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            <span>Webcam</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={sourceTab === "video"}
            onClick={() => onChangeSourceTab("video")}
            className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
              sourceTab === "video"
                ? "bg-[#2DD4BF] text-[#0B1220]"
                : "text-[#94A3B8] hover:text-[#F1F5F9]"
            }`}
          >
            <Video className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            <span>Video có sẵn</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={sourceTab === "image"}
            onClick={() => onChangeSourceTab("image")}
            className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
              sourceTab === "image"
                ? "bg-[#2DD4BF] text-[#0B1220]"
                : "text-[#94A3B8] hover:text-[#F1F5F9]"
            }`}
          >
            <ImageIcon className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
            <span>Ảnh tĩnh</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {sourceTab === "webcam" && (
            <>
              <button
                type="button"
                onClick={onToggleMirror}
                aria-pressed={mirrored}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                  mirrored
                    ? "border-[#2DD4BF]/50 bg-[#2DD4BF]/12 text-[#2DD4BF]"
                    : "border-[#253349] bg-[#0B1220] text-[#94A3B8] hover:text-[#F1F5F9]"
                }`}
              >
                <FlipHorizontal2 className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>Lật gương</span>
              </button>

              {!cameraActive ? (
                <button
                  type="button"
                  onClick={lifecycleStatus === "requesting_permission" ? onStopCamera : onStartCamera}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#2DD4BF] px-3.5 py-1.5 text-sm font-semibold text-[#0B1220] hover:bg-[#5EEAD4] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  <Camera className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
                  <span>{lifecycleStatus === "requesting_permission" ? "Hủy mở camera" : "Bật camera"}</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onStopCamera}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#EF4444]/50 bg-[#EF4444]/15 px-3.5 py-1.5 text-sm font-semibold text-[#F87171] hover:bg-[#EF4444]/25"
                >
                  <CameraOff className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
                  <span>Dừng camera</span>
                </button>
              )}
            </>
          )}

          {sourceTab === "video" && (
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-[#2DD4BF] px-3.5 py-1.5 text-sm font-semibold text-[#0B1220] hover:bg-[#5EEAD4]">
              <Upload className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
              <span>Chọn tệp video</span>
              <input
                type="file"
                accept="video/*"
                onChange={handleVideoFileChange}
                className="sr-only"
              />
            </label>
          )}

          {sourceTab === "image" && (
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-[#2DD4BF] px-3.5 py-1.5 text-sm font-semibold text-[#0B1220] hover:bg-[#5EEAD4]">
              <Upload className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
              <span>Chọn ảnh (JPG/PNG)</span>
              <input
                type="file"
                accept="image/*"
                onChange={handleImageFileChange}
                className="sr-only"
              />
            </label>
          )}
        </div>
      </div>

      {/* Prototype Scene Controls (only visible in Chế độ minh họa) */}
      {demoMode && (
        <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-[#F59E0B]/30 bg-[#F59E0B]/8 px-3 py-2 text-xs">
          <span className="font-medium text-[#F59E0B] mr-1">
            Cảnh minh họa:
          </span>
          {(
            [
              { id: "confident_happy", label: "Nhận diện rõ (Vui vẻ)" },
              { id: "uncertain_low_light", label: "Ánh sáng yếu (Chưa chắc)" },
              { id: "multi_face", label: "Nhiều khuôn mặt" },
              { id: "no_face", label: "Không có khuôn mặt" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onChangeDemoStateOverride(null);
                onChangeDemoScene(item.id);
              }}
              className={`rounded-md border px-2 py-1 transition-colors ${
                demoStateOverride === null && demoScene === item.id
                  ? "border-[#F59E0B] bg-[#F59E0B]/20 text-[#F1F5F9]"
                  : "border-[#253349] bg-[#0B1220] text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              {item.label}
            </button>
          ))}
          <span className="text-[#94A3B8] mx-1">|</span>
          {(
            [
              { id: "camera_off", label: "Camera tắt" },
              { id: "permission_denied", label: "Từ chối quyền" },
              { id: "missing_checkpoint", label: "Thiếu checkpoint" },
              { id: "service_disconnected", label: "Mất kết nối" },
            ] as const
          ).map((st) => (
            <button
              key={st.id}
              type="button"
              onClick={() => onChangeDemoStateOverride(st.id)}
              className={`rounded-md border px-2 py-1 transition-colors ${
                demoStateOverride === st.id
                  ? "border-[#F59E0B] bg-[#F59E0B]/20 text-[#F1F5F9]"
                  : "border-[#253349] bg-[#0B1220] text-[#94A3B8] hover:text-[#F1F5F9]"
              }`}
            >
              {st.label}
            </button>
          ))}
        </div>
      )}

      {/* 16:9 Viewport */}
      <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-[#253349] bg-[#080E1A]">
        {/* Real video / webcam stream */}
        <video
          ref={videoRef}
          playsInline
          muted={sourceTab === "webcam"}
          src={sourceTab === "video" && videoUrl ? videoUrl : undefined}
          onLoadedMetadata={onVideoLoadedMetadata}
          onTimeUpdate={onVideoTimeUpdate}
          onEnded={onVideoEnded}
          onError={onVideoError}
          className={`h-full w-full object-contain ${
            sourceTab === "webcam" && mirrored ? "-scale-x-100" : ""
          } ${
            (sourceTab === "webcam" && cameraActive) ||
            (sourceTab === "video" && videoUrl && lifecycleStatus !== "video_unreadable")
              ? "block"
              : "hidden"
          }`}
        />

        {/* Uploaded static image */}
        {hasVisibleImage && imageUrl && (
          <>
            <img
              src={imageUrl}
              alt={imageFileName ?? "Ảnh tĩnh đầu vào"}
              onError={onImageError}
              className="h-full w-full object-contain"
            />
            {imageAnalyzing && (
              <div
                role="status"
                aria-live="polite"
                className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#080E1A]/55 backdrop-blur-[1px]"
              >
                <div className="inline-flex items-center gap-2 rounded-lg border border-[#2DD4BF]/40 bg-[#0B1220]/95 px-4 py-2 text-xs font-medium text-[#F1F5F9] shadow-lg">
                  <Loader2 className="h-4 w-4 animate-spin text-[#2DD4BF]" aria-hidden="true" />
                  <span>Đang phân tích ảnh...</span>
                </div>
              </div>
            )}
          </>
        )}

        {/* Illustrative prototype canvas */}
        {showIllustrativeScene && <IllustrativePortraitScene scene={demoScene} />}

        {/* Bounding boxes overlay */}
        {(cameraActive || hasVisibleVideo || hasVisibleImage || showIllustrativeScene) && (
          <FaceOverlayCanvas
            frameWidth={frameWidth}
            frameHeight={frameHeight}
            faces={faces}
            selectedFaceId={selectedFaceId}
            onSelectFace={onSelectFace}
            mirrored={sourceTab === "webcam" && mirrored && cameraActive}
          />
        )}

        {/* Non-streaming placeholder / error overlays */}
        {!cameraActive && !showIllustrativeScene && !hasVisibleVideo && !hasVisibleImage && (
          <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
            {lifecycleStatus === "permission_denied" ||
            lifecycleStatus === "camera_not_found" ||
            lifecycleStatus === "video_unreadable" ||
            lifecycleStatus === "invalid_image" ||
            lifecycleStatus === "missing_checkpoint" ? (
              <div className="max-w-md space-y-2.5">
                <AlertCircle
                  className="mx-auto h-9 w-9 text-[#EF4444]"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <div className="text-base font-semibold text-[#F1F5F9]">
                  {badgeMeta.label}
                </div>
                <p className="text-sm text-[#94A3B8]">{statusMessage}</p>
              </div>
            ) : lifecycleStatus === "service_disconnected" && demoMode ? (
              <div className="max-w-md space-y-2.5">
                <WifiOff
                  className="mx-auto h-9 w-9 text-[#94A3B8]"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <div className="text-base font-semibold text-[#F1F5F9]">
                  Mất kết nối dịch vụ suy luận
                </div>
                <p className="text-sm text-[#94A3B8]">
                  Bạn vẫn có thể bật camera, chọn video hoặc tải ảnh để xem trước cục bộ.
                </p>
              </div>
            ) : (
              <div className="max-w-md space-y-2.5">
                {sourceTab === "webcam" ? (
                  <Camera
                    className="mx-auto h-9 w-9 text-[#94A3B8]"
                    strokeWidth={1.5}
                    aria-hidden="true"
                  />
                ) : sourceTab === "video" ? (
                  <Video
                    className="mx-auto h-9 w-9 text-[#94A3B8]"
                    strokeWidth={1.5}
                    aria-hidden="true"
                  />
                ) : (
                  <ImageIcon
                    className="mx-auto h-9 w-9 text-[#94A3B8]"
                    strokeWidth={1.5}
                    aria-hidden="true"
                  />
                )}
                <div className="text-base font-medium text-[#F1F5F9]">
                  {sourceTab === "webcam"
                    ? lifecycleStatus === "requesting_permission"
                      ? "Đang xin quyền truy cập camera..."
                      : "Bật camera để bắt đầu"
                    : sourceTab === "video"
                      ? "Chọn một tệp video để phát và thử nghiệm"
                      : "Chọn một ảnh khuôn mặt (JPG/PNG) để phân tích"}
                </div>
                <p className="text-xs text-[#94A3B8]">
                  {sourceTab === "webcam"
                    ? "Trình duyệt chỉ hỏi quyền camera sau khi bạn bấm nút Bật camera. Không lưu ảnh camera mặc định."
                    : sourceTab === "video"
                      ? "Hỗ trợ xem trước MP4/WebM ngay cả khi chưa kết nối mô hình suy luận."
                      : "Tự động phát hiện 1 hoặc nhiều khuôn mặt (kèm chế độ mở rộng tầm xa cho ảnh nhóm/ảnh chụp xa)."}
                </p>
              </div>
            )}
          </div>
        )}

        {/* Corner warning overlay when checkpoint missing / loading while stream is visible */}
        {(cameraActive || hasVisibleVideo || hasVisibleImage) &&
          (lifecycleStatus === "missing_checkpoint" ||
            lifecycleStatus === "invalid_image" ||
            lifecycleStatus === "loading_model" ||
            lifecycleStatus === "service_disconnected") && (
            <div className="pointer-events-none absolute bottom-3 left-3 max-w-md rounded-lg border border-[#253349] bg-[#0B1220]/90 px-3 py-2 text-xs text-[#F1F5F9]">
              <span className="font-semibold text-[#F59E0B]">{badgeMeta.label}: </span>
              <span className="text-[#94A3B8]">{statusMessage}</span>
            </div>
          )}
      </div>

      {/* Static image metadata strip */}
      {sourceTab === "image" && imageFileName && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#253349] bg-[#0B1220] px-3.5 py-2 text-xs text-[#94A3B8]">
          <div className="truncate">
            Ảnh đang phân tích: <span className="text-[#F1F5F9]">{imageFileName}</span>
          </div>
          <span className="text-[11px]">Đổi mô hình hoặc TTA ở khung bên phải để phân tích lại ngay</span>
        </div>
      )}

      {/* Video timeline controls */}
      {sourceTab === "video" && videoUrl && (
        <div className="flex flex-wrap items-center gap-3 rounded-lg border border-[#253349] bg-[#0B1220] px-3.5 py-2.5">
          <button
            type="button"
            onClick={onToggleVideoPlay}
            aria-label={videoPlaying ? "Tạm dừng video" : "Phát video"}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#2DD4BF] px-2.5 py-1.5 text-xs font-semibold text-[#0B1220] hover:bg-[#5EEAD4]"
          >
            {videoPlaying ? (
              <>
                <Pause className="h-3.5 w-3.5" strokeWidth={2} aria-hidden="true" />
                <span>Tạm dừng</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" strokeWidth={2} aria-hidden="true" />
                <span>Phát</span>
              </>
            )}
          </button>

          <input
            type="range"
            aria-label="Thanh thời gian video"
            min={0}
            max={videoDuration || 0}
            step={0.1}
            value={Math.min(videoCurrentTime, videoDuration || 0)}
            onChange={(e) => onSeekVideo(Number(e.target.value))}
            className="min-w-[140px] flex-1 accent-[#2DD4BF]"
          />

          <div className="text-xs tabular-nums text-[#94A3B8]">
            {formatSeconds(videoCurrentTime)} / {formatSeconds(videoDuration)}
          </div>

          {videoFileName && (
            <div className="w-full truncate text-xs text-[#94A3B8] sm:w-auto sm:max-w-[220px]">
              Tệp: <span className="text-[#F1F5F9]">{videoFileName}</span>
            </div>
          )}
        </div>
      )}

      {/* Telemetry & Status bar below preview */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#253349] pt-3.5 text-xs">
        <div className="flex flex-wrap items-center gap-4 sm:gap-6">
          <div>
            <span className="text-[#94A3B8]">Số khuôn mặt: </span>
            <span className="tabular-nums font-semibold text-[#F1F5F9]">
              {cameraActive || hasVisibleVideo || hasVisibleImage || showIllustrativeScene
                ? faces.length
                : "—"}
            </span>
          </div>
          <div>
            <span className="text-[#94A3B8]">FPS suy luận: </span>
            <span className="tabular-nums font-semibold text-[#F1F5F9]">
              {fps !== null ? fps.toFixed(1) : "—"}
            </span>
          </div>
          <div>
            <span className="text-[#94A3B8]">Độ trễ: </span>
            <span className="tabular-nums font-semibold text-[#F1F5F9]">
              {latencyMs !== null ? `${latencyMs.toFixed(0)} ms` : "—"}
            </span>
          </div>
        </div>

        <StatusBadge tone={badgeMeta.tone} label={badgeMeta.label} />
      </div>
    </section>
  );
}
