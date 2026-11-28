import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchInferenceHealth,
  getApiBaseUrl,
  predictSingleFrame,
} from "../adapters/inferenceAdapter";
import { ServiceConnectionPill } from "../components/common/StatusBadge";
import {
  CameraViewport,
  type InputSourceTab,
} from "../components/demo/CameraViewport";
import { EmotionScoreList } from "../components/demo/EmotionScoreList";
import { ModelConfigCard } from "../components/demo/ModelConfigCard";
import { DEFAULT_EMOTION_ORDER } from "../constants/emotions";
import {
  buildDemoInferenceResult,
  DEMO_INFERENCE_CAPABILITIES,
  type DemoPresetScene,
} from "../data/demoFixtures";
import type {
  DemoLifecycleStatus,
  InferenceCapabilities,
  InferenceFrameResult,
  ModelArch,
} from "../types/fer";

interface DemoPageProps {
  demoMode: boolean;
}

export function DemoPage({ demoMode }: DemoPageProps) {
  const [sourceTab, setSourceTab] = useState<InputSourceTab>("webcam");
  const [selectedModel, setSelectedModel] = useState<ModelArch>("cnn");
  const [capabilities, setCapabilities] = useState<InferenceCapabilities | null>(null);
  const [loadingHealth, setLoadingHealth] = useState(false);

  // Advanced inference options (CLI defaults: threshold 0.45, smoothing 0.4, min_confidence 0.6)
  const [tta, setTta] = useState(false);
  const [emotionThreshold, setEmotionThreshold] = useState(0.45);
  const [smoothingAlpha, setSmoothingAlpha] = useState(0.4);
  const [minConfidence, setMinConfidence] = useState(0.6);

  // Webcam & Video state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cameraRequest = useRef(0);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [mirrored, setMirrored] = useState(true);
  const [cameraErrorStatus, setCameraErrorStatus] =
    useState<DemoLifecycleStatus | null>(null);
  const [cameraStatusMessage, setCameraStatusMessage] = useState("");

  const [videoFileName, setVideoFileName] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoPlaying, setVideoPlaying] = useState(false);
  const [videoCurrentTime, setVideoCurrentTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoUnreadable, setVideoUnreadable] = useState(false);

  // Static image state
  const [imageFileName, setImageFileName] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [imageNaturalSize, setImageNaturalSize] = useState<{ w: number; h: number } | null>(null);

  // Inference state (single in-flight request)
  const inFlightRef = useRef(false);
  const abortControllerRef = useRef<AbortController | null>(null);
  const sessionIdRef = useRef(`session-${Date.now()}`);

  const [inferenceResult, setInferenceResult] =
    useState<InferenceFrameResult | null>(null);
  const [selectedFaceId, setSelectedFaceId] = useState<number | null>(null);
  const [apiErrorStatus, setApiErrorStatus] =
    useState<DemoLifecycleStatus | null>(null);
  const [apiErrorMessage, setApiErrorMessage] = useState("");
  const [measuredFps, setMeasuredFps] = useState<number | null>(null);
  const [measuredLatency, setMeasuredLatency] = useState<number | null>(null);

  // Demo/Prototype mode states
  const [demoScene, setDemoScene] = useState<DemoPresetScene>("confident_happy");
  const [demoStateOverride, setDemoStateOverride] =
    useState<DemoLifecycleStatus | null>(null);

  const effectiveCapabilities: InferenceCapabilities = demoMode
    ? DEMO_INFERENCE_CAPABILITIES
    : capabilities ?? {
        connected: false,
        models: {
          cnn: {
            arch: "cnn",
            label: "CNN tự thiết kế",
            available: false,
            weightsPath: "weights/cnn_clahe_only_30ep/best_emotion_model.pth",
            initialization: "random",
            sha256: null,
            preprocessing: { img_size: 224, clahe: true, gamma: false, grayscale: true },
          },
          resnet50: {
            arch: "resnet50",
            label: "ResNet-50",
            available: false,
            weightsPath: "weights/resnet50_scratch/best_emotion_model.pth",
            initialization: "random",
            sha256: null,
            preprocessing: { img_size: 224, clahe: true, gamma: false, grayscale: true },
          },
        },
        supportsTta: false,
        supportsThreshold: false,
        supportsSmoothing: false,
        supportsMinConfidence: false,
        defaultEmotionThreshold: 0.45,
        defaultSmoothingAlpha: 0.4,
        defaultMinConfidence: 0.6,
      };

  const cancelInFlightInference = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    inFlightRef.current = false;
    sessionIdRef.current = `session-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
    setInferenceResult(null);
    setSelectedFaceId(null);
    setMeasuredFps(null);
    setMeasuredLatency(null);
    setApiErrorStatus(null);
    setApiErrorMessage("");
  }, []);

  const stopCameraTracks = useCallback(() => {
    cameraRequest.current += 1;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current?.srcObject) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  // Check API health when not in demoMode
  useEffect(() => {
    if (demoMode) {
      setLoadingHealth(false);
      return;
    }
    const baseUrl = getApiBaseUrl();
    if (!baseUrl) {
      setCapabilities(null);
      setLoadingHealth(false);
      return;
    }
    const controller = new AbortController();
    let disposed = false;
    const timeout = window.setTimeout(() => controller.abort(), 10000);
    setLoadingHealth(true);
    fetchInferenceHealth(controller.signal)
      .then((cap) => {
        if (disposed) return;
        setCapabilities(cap);
        setLoadingHealth(false);
      })
      .catch(() => {
        if (disposed) return;
        setCapabilities(null);
        setLoadingHealth(false);
      }).finally(() => window.clearTimeout(timeout));
    return () => {
      disposed = true;
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [demoMode]);

  // Cleanup camera & video blob URLs on unmount
  useEffect(() => {
    return () => {
      cameraRequest.current += 1;
      cancelInFlightInference();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
    };
  }, [cancelInFlightInference]);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  useEffect(() => {
    return () => {
      if (imageUrl) URL.revokeObjectURL(imageUrl);
    };
  }, [imageUrl]);

  const handleChangeSourceTab = (nextTab: InputSourceTab) => {
    if (nextTab === sourceTab) return;
    cancelInFlightInference();
    if (nextTab !== "webcam") {
      stopCameraTracks();
      setCameraErrorStatus(null);
    }
    if (nextTab !== "video") {
      if (videoRef.current) {
        videoRef.current.pause();
      }
      setVideoPlaying(false);
    }
    setSourceTab(nextTab);
  };

  const handleSelectModel = (arch: ModelArch) => {
    if (arch === selectedModel) return;
    cancelInFlightInference();
    setSelectedModel(arch);
  };

  const handleStartCamera = async () => {
    const request = ++cameraRequest.current;
    cancelInFlightInference();
    setCameraErrorStatus("requesting_permission");
    setCameraStatusMessage("");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraErrorStatus("camera_not_found");
      setCameraStatusMessage(
        "Trình duyệt hoặc thiết bị không hỗ trợ API camera (MediaDevices)."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });

      if (cameraRequest.current !== request) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      streamRef.current = stream;
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (cameraRequest.current !== request) return;
        stopCameraTracks();
        cancelInFlightInference();
        setCameraErrorStatus("camera_not_found");
        setCameraStatusMessage("Camera đã ngắt kết nối. Hãy kết nối lại và bấm Bật camera.");
      }, { once: true });
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
      }
      if (cameraRequest.current !== request) return;
      setCameraActive(true);
      setCameraErrorStatus(null);
      setCameraStatusMessage("");
    } catch (err) {
      if (cameraRequest.current !== request) return;
      stopCameraTracks();
      const name = err instanceof DOMException ? err.name : "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setCameraErrorStatus("permission_denied");
        setCameraStatusMessage(
          "Quyền truy cập camera bị từ chối. Hãy cho phép camera trong thanh địa chỉ trình duyệt rồi thử lại."
        );
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setCameraErrorStatus("camera_not_found");
        setCameraStatusMessage(
          "Không tìm thấy thiết bị camera khả dụng. Kiểm tra kết nối camera hoặc chuyển sang tab Video có sẵn."
        );
      } else {
        setCameraErrorStatus("camera_not_found");
        setCameraStatusMessage(
          "Không thể khởi động camera. Thiết bị có thể đang được ứng dụng khác sử dụng."
        );
      }
    }
  };

  const handleStopCamera = () => {
    cancelInFlightInference();
    stopCameraTracks();
    setCameraErrorStatus(null);
    setCameraStatusMessage("");
  };

  const handleSelectVideoFile = (file: File) => {
    cancelInFlightInference();
    stopCameraTracks();
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const objectUrl = URL.createObjectURL(file);
    setVideoFileName(file.name);
    setVideoUrl(objectUrl);
    setVideoPlaying(false);
    setVideoCurrentTime(0);
    setVideoDuration(0);
    setVideoUnreadable(false);
  };

  const handleSelectImageFile = (file: File) => {
    cancelInFlightInference();
    stopCameraTracks();
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    const objectUrl = URL.createObjectURL(file);
    setImageFileName(file.name);
    setImageUrl(objectUrl);
    setImageDataUrl(null);
    setImageNaturalSize(null);

    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== "string") {
        setApiErrorStatus("invalid_image");
        setApiErrorMessage("Không đọc được tệp ảnh. Hãy chọn ảnh JPG/PNG hợp lệ.");
        return;
      }
      const img = new Image();
      img.onload = () => {
        const maxDim = 960;
        const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
        const targetW = Math.max(1, Math.round(img.naturalWidth * scale));
        const targetH = Math.max(1, Math.round(img.naturalHeight * scale));
        const canvas = document.createElement("canvas");
        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          setImageDataUrl(reader.result as string);
          setImageNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
          return;
        }
        ctx.drawImage(img, 0, 0, targetW, targetH);
        setImageNaturalSize({ w: targetW, h: targetH });
        setImageDataUrl(canvas.toDataURL("image/jpeg", 0.9));
      };
      img.onerror = () => {
        setApiErrorStatus("invalid_image");
        setApiErrorMessage("Tệp ảnh bị lỗi hoặc không đúng định dạng hình ảnh.");
      };
      img.src = reader.result;
    };
    reader.onerror = () => {
      setApiErrorStatus("invalid_image");
      setApiErrorMessage("Không thể đọc tệp ảnh đã chọn.");
    };
    reader.readAsDataURL(file);
  };

  const handleToggleVideoPlay = () => {
    const video = videoRef.current;
    if (!video || videoUnreadable) return;
    if (video.paused) {
      video.play().then(() => setVideoPlaying(true)).catch(() => setVideoUnreadable(true));
    } else {
      video.pause();
      setVideoPlaying(false);
    }
  };

  const handleSeekVideo = (time: number) => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = time;
    setVideoCurrentTime(time);
  };

  // Single in-flight live inference loop for active webcam or playing video
  const isLiveStreaming =
    !demoMode &&
    effectiveCapabilities.connected &&
    ((sourceTab === "webcam" && cameraActive) ||
      (sourceTab === "video" && Boolean(videoUrl) && videoPlaying && !videoUnreadable));

  useEffect(() => {
    if (!isLiveStreaming) return;

    let cancelled = false;
    let timerId: number | null = null;

    const tick = async () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (
        !video ||
        video.readyState < 2 ||
        video.videoWidth === 0 ||
        video.videoHeight === 0 ||
        inFlightRef.current
      ) {
        timerId = window.setTimeout(tick, 120);
        return;
      }

      if (!effectiveCapabilities.models[selectedModel].available) {
        setApiErrorStatus("missing_checkpoint");
        setApiErrorMessage(
          `Không tìm thấy checkpoint cho mô hình ${effectiveCapabilities.models[selectedModel].label}.`
        );
        setInferenceResult(null);
        return;
      }

      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const canvas = captureCanvasRef.current;
      const scale = Math.min(1, 640 / Math.max(1, video.videoWidth));
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        timerId = window.setTimeout(tick, 120);
        return;
      }
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 20000);
      abortControllerRef.current = controller;
      inFlightRef.current = true;
      const started = performance.now();

      try {
        let imageDataUrl: string;
        try {
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          imageDataUrl = canvas.toDataURL("image/jpeg", 0.8);
        } catch {
          throw new Error("INVALID_IMAGE");
        }
        const res = await predictSingleFrame(
          {
            imageDataUrl,
            model: selectedModel,
            tta,
            emotionThreshold,
            smoothingAlpha,
            minConfidence,
            sourceSessionId: sessionIdRef.current,
            fullRangeFallback: sourceTab === "video",
          },
          controller.signal
        );
        if (cancelled) return;
        const elapsed = performance.now() - started;
        setApiErrorStatus(null);
        setApiErrorMessage("");
        setInferenceResult(res);
        setMeasuredLatency(elapsed);
        setMeasuredFps(elapsed > 0 ? 1000 / (elapsed + 40) : null);

        // Clear stale face selection or reset to first face if missing
        setSelectedFaceId((prev) => {
          if (res.faces.length === 0) return null;
          if (prev !== null && res.faces.some((f) => f.id === prev)) return prev;
          return res.faces[0].id;
        });
      } catch (err) {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : "";
        if (msg === "MISSING_CHECKPOINT") {
          setApiErrorStatus("missing_checkpoint");
          setApiErrorMessage("Thiếu tệp trọng số (.pth) cho mô hình đã chọn.");
        } else if (msg === "INVALID_IMAGE") {
          setApiErrorStatus("invalid_image");
          setApiErrorMessage("Không đọc được khung hình. Hãy thử khung hình hoặc video khác.");
        } else {
          setApiErrorStatus("service_disconnected");
          setApiErrorMessage(controller.signal.aborted ? "API chưa trả kết quả sau 20 giây." : "Yêu cầu suy luận thất bại. Kiểm tra dịch vụ Python.");
        }
        setInferenceResult(null);
        setSelectedFaceId(null);
        setMeasuredFps(null);
        setMeasuredLatency(null);
      } finally {
        window.clearTimeout(timeout);
        if (abortControllerRef.current === controller) inFlightRef.current = false;
        if (!cancelled) {
          timerId = window.setTimeout(tick, 40);
        }
      }
    };

    timerId = window.setTimeout(tick, 60);
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
      inFlightRef.current = false;
    };
  }, [
    isLiveStreaming,
    selectedModel,
    tta,
    emotionThreshold,
    smoothingAlpha,
    minConfidence,
    effectiveCapabilities,
    sourceTab,
  ]);

  // Single-shot inference for uploaded static image (re-runs when model/options change)
  useEffect(() => {
    if (demoMode || sourceTab !== "image" || !imageDataUrl || !effectiveCapabilities.connected) {
      return;
    }
    if (!effectiveCapabilities.models[selectedModel].available) {
      setApiErrorStatus("missing_checkpoint");
      setApiErrorMessage(
        `Không tìm thấy checkpoint cho mô hình ${effectiveCapabilities.models[selectedModel].label}.`
      );
      setInferenceResult(null);
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 20000);
    const started = performance.now();

    predictSingleFrame(
      {
        imageDataUrl,
        model: selectedModel,
        tta,
        emotionThreshold,
        smoothingAlpha: 1.0,
        minConfidence,
        sourceSessionId: "static-image",
        fullRangeFallback: true,
      },
      controller.signal
    )
      .then((res) => {
        if (cancelled) return;
        const elapsed = performance.now() - started;
        setApiErrorStatus(null);
        setApiErrorMessage("");
        setInferenceResult(res);
        setMeasuredLatency(res.latencyMs ?? elapsed);
        setMeasuredFps(null);
        setSelectedFaceId(res.faces.length > 0 ? res.faces[0].id : null);
      })
      .catch((err) => {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : "";
        if (msg === "MISSING_CHECKPOINT") {
          setApiErrorStatus("missing_checkpoint");
          setApiErrorMessage("Thiếu tệp trọng số (.pth) cho mô hình đã chọn.");
        } else if (msg === "INVALID_IMAGE") {
          setApiErrorStatus("invalid_image");
          setApiErrorMessage("Không đọc được ảnh tải lên. Hãy chọn ảnh JPG/PNG khác.");
        } else {
          setApiErrorStatus("service_disconnected");
          setApiErrorMessage(
            controller.signal.aborted
              ? "API chưa trả kết quả sau 20 giây."
              : "Yêu cầu suy luận thất bại. Kiểm tra dịch vụ Python."
          );
        }
        setInferenceResult(null);
        setSelectedFaceId(null);
      })
      .finally(() => window.clearTimeout(timeout));

    return () => {
      cancelled = true;
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [
    demoMode,
    sourceTab,
    imageDataUrl,
    selectedModel,
    tta,
    emotionThreshold,
    minConfidence,
    effectiveCapabilities,
  ]);

  // Determine displayed inference payload (live vs demo prototype fixture)
  const useDemoFixtureFrame =
    demoMode &&
    !cameraActive &&
    !(sourceTab === "video" && videoUrl) &&
    !(sourceTab === "image" && imageUrl) &&
    demoStateOverride === null;

  const activeFrameResult = useDemoFixtureFrame
    ? buildDemoInferenceResult(demoScene, selectedModel, emotionThreshold)
    : inferenceResult;

  // Derive lifecycle status strictly from current priority order
  let lifecycleStatus: DemoLifecycleStatus = "camera_off";
  let statusMessage = "";

  if (demoMode && demoStateOverride !== null) {
    lifecycleStatus = demoStateOverride;
    if (demoStateOverride === "permission_denied") {
      statusMessage =
        "Quyền truy cập camera bị từ chối trong trình duyệt. Cấp quyền rồi bấm Bật camera lại.";
    } else if (demoStateOverride === "missing_checkpoint") {
      statusMessage =
        "Không tìm thấy tệp trọng số best_emotion_model.pth cho kiến trúc đã chọn.";
    } else if (demoStateOverride === "service_disconnected") {
      statusMessage = "Không thể kết nối tới API suy luận.";
    }
  } else if (sourceTab === "webcam" && cameraErrorStatus) {
    lifecycleStatus = cameraErrorStatus;
    statusMessage = cameraStatusMessage;
  } else if (sourceTab === "video" && videoUnreadable) {
    lifecycleStatus = "video_unreadable";
    statusMessage =
      "Không đọc được tệp video này. Vui lòng thử tệp MP4 hoặc WebM hợp lệ.";
  } else if (loadingHealth) {
    lifecycleStatus = "loading_model";
    statusMessage = "Đang kiểm tra trạng thái dịch vụ suy luận...";
  } else if (apiErrorStatus) {
    lifecycleStatus = apiErrorStatus;
    statusMessage = apiErrorMessage;
  } else if (
    !demoMode &&
    !effectiveCapabilities.connected &&
    (cameraActive || (sourceTab === "video" && videoUrl) || (sourceTab === "image" && imageUrl))
  ) {
    lifecycleStatus = "service_disconnected";
    statusMessage = "Chưa kết nối mô hình. Đang hiển thị xem trước hình ảnh cục bộ.";
  } else if (
    !demoMode &&
    effectiveCapabilities.connected &&
    !effectiveCapabilities.models[selectedModel].available &&
    (cameraActive || (sourceTab === "video" && videoUrl) || (sourceTab === "image" && imageUrl))
  ) {
    lifecycleStatus = "missing_checkpoint";
    statusMessage = `Thiếu checkpoint cho ${effectiveCapabilities.models[selectedModel].label}.`;
  } else if (activeFrameResult) {
    if (activeFrameResult.faces.length === 0) {
      lifecycleStatus = "no_face_detected";
    } else {
      const primaryFace =
        activeFrameResult.faces.find((f) => f.id === selectedFaceId) ??
        activeFrameResult.faces[0];
      lifecycleStatus = primaryFace.uncertain ? "uncertain" : "detecting";
    }
  } else if (cameraActive || (sourceTab === "video" && videoPlaying) || (sourceTab === "image" && Boolean(imageUrl))) {
    lifecycleStatus = "detecting";
  }

  const serviceHeaderMode = demoMode
    ? "demo"
    : effectiveCapabilities.connected
      ? "connected"
      : "disconnected";

  const displayedFaces =
    lifecycleStatus === "missing_checkpoint" ||
    lifecycleStatus === "service_disconnected" ||
    lifecycleStatus === "camera_off" ||
    lifecycleStatus === "permission_denied"
      ? []
      : activeFrameResult?.faces ?? [];

  const displayedLabels = activeFrameResult?.labels ?? [...DEFAULT_EMOTION_ORDER];
  const displayedFrameW =
    activeFrameResult?.frameWidth ??
    (sourceTab === "image" ? imageNaturalSize?.w : videoRef.current?.videoWidth) ??
    960;
  const displayedFrameH =
    activeFrameResult?.frameHeight ??
    (sourceTab === "image" ? imageNaturalSize?.h : videoRef.current?.videoHeight) ??
    540;

  const displayedFps = useDemoFixtureFrame
    ? activeFrameResult?.fps ?? null
    : measuredFps;
  const displayedLatency = useDemoFixtureFrame
    ? activeFrameResult?.latencyMs ?? null
    : measuredLatency;

  const originLabel = useDemoFixtureFrame
    ? "Dữ liệu minh họa"
    : effectiveCapabilities.connected
      ? "Mô hình đang kết nối"
      : "Chưa kết nối mô hình";

  return (
    <div className="space-y-5">
      {/* Page Header */}
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#F1F5F9]">
            Nhận diện biểu cảm khuôn mặt
          </h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Thử nghiệm với webcam hoặc video
          </p>
        </div>

        <ServiceConnectionPill mode={serviceHeaderMode} />
      </header>

      {/* Main 65% / 35% Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
        <div className="lg:col-span-8">
          <CameraViewport
            sourceTab={sourceTab}
            onChangeSourceTab={handleChangeSourceTab}
            demoMode={demoMode}
            demoScene={demoScene}
            onChangeDemoScene={setDemoScene}
            demoStateOverride={demoStateOverride}
            onChangeDemoStateOverride={setDemoStateOverride}
            lifecycleStatus={lifecycleStatus}
            videoRef={videoRef}
            cameraActive={cameraActive}
            mirrored={mirrored}
            onToggleMirror={() => setMirrored((m) => !m)}
            onStartCamera={handleStartCamera}
            onStopCamera={handleStopCamera}
            videoFileName={videoFileName}
            videoUrl={videoUrl}
            videoPlaying={videoPlaying}
            videoCurrentTime={videoCurrentTime}
            videoDuration={videoDuration}
            onSelectVideoFile={handleSelectVideoFile}
            onToggleVideoPlay={handleToggleVideoPlay}
            onSeekVideo={handleSeekVideo}
            onVideoLoadedMetadata={() => {
              if (videoRef.current) {
                setVideoDuration(videoRef.current.duration || 0);
              }
            }}
            onVideoTimeUpdate={() => {
              if (videoRef.current) {
                setVideoCurrentTime(videoRef.current.currentTime || 0);
              }
            }}
            onVideoEnded={() => setVideoPlaying(false)}
            onVideoError={() => {
              setVideoPlaying(false);
              setVideoUnreadable(true);
              cancelInFlightInference();
            }}
            imageFileName={imageFileName}
            imageUrl={imageUrl}
            onSelectImageFile={handleSelectImageFile}
            onImageError={() => {
              setApiErrorStatus("invalid_image");
              setApiErrorMessage("Không thể hiển thị ảnh đã chọn.");
            }}
            frameWidth={displayedFrameW}
            frameHeight={displayedFrameH}
            faces={displayedFaces}
            selectedFaceId={selectedFaceId}
            onSelectFace={setSelectedFaceId}
            fps={displayedFps}
            latencyMs={displayedLatency}
            statusMessage={statusMessage}
          />
        </div>

        <div className="space-y-5 lg:col-span-4">
          <EmotionScoreList
            labels={displayedLabels}
            faces={displayedFaces}
            selectedFaceId={selectedFaceId}
            onSelectFace={setSelectedFaceId}
            emotionThreshold={emotionThreshold}
            isActiveSource={
              cameraActive ||
              (sourceTab === "video" && Boolean(videoUrl)) ||
              (sourceTab === "image" && Boolean(imageUrl)) ||
              useDemoFixtureFrame
            }
            serviceConnected={effectiveCapabilities.connected}
            originLabel={originLabel}
          />

          <ModelConfigCard
            capabilities={effectiveCapabilities}
            selectedModel={selectedModel}
            onSelectModel={handleSelectModel}
            tta={tta}
            onChangeTta={setTta}
            emotionThreshold={emotionThreshold}
            onChangeEmotionThreshold={setEmotionThreshold}
            smoothingAlpha={smoothingAlpha}
            onChangeSmoothingAlpha={setSmoothingAlpha}
            minConfidence={minConfidence}
            onChangeMinConfidence={setMinConfidence}
          />
        </div>
      </div>
    </div>
  );
}
