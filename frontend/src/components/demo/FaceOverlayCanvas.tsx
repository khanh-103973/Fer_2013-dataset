import { useEffect, useRef } from "react";
import { getEmotionColor, getEmotionViLabel } from "../../constants/emotions";
import type { FacePrediction } from "../../types/fer";

interface FaceOverlayCanvasProps {
  frameWidth: number;
  frameHeight: number;
  faces: FacePrediction[];
  selectedFaceId: number | null;
  onSelectFace: (faceId: number) => void;
  mirrored?: boolean;
}

export function computeContainedRect(
  containerW: number,
  containerH: number,
  sourceW: number,
  sourceH: number
) {
  if (containerW <= 0 || containerH <= 0 || sourceW <= 0 || sourceH <= 0) {
    return { offsetX: 0, offsetY: 0, width: containerW, height: containerH };
  }
  const containerRatio = containerW / containerH;
  const sourceRatio = sourceW / sourceH;
  if (sourceRatio > containerRatio) {
    const width = containerW;
    const height = containerW / sourceRatio;
    return {
      offsetX: 0,
      offsetY: (containerH - height) / 2,
      width,
      height,
    };
  }
  const height = containerH;
  const width = containerH * sourceRatio;
  return {
    offsetX: (containerW - width) / 2,
    offsetY: 0,
    width,
    height,
  };
}

export function FaceOverlayCanvas({
  frameWidth,
  frameHeight,
  faces,
  selectedFaceId,
  onSelectFace,
  mirrored = false,
}: FaceOverlayCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const renderedRectsRef = useRef<
    Array<{ id: number; x: number; y: number; w: number; h: number }>
  >([]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const draw = () => {
      const rect = parent.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const cssW = Math.max(1, Math.round(rect.width));
      const cssH = Math.max(1, Math.round(rect.height));

      if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
        canvas.width = cssW * dpr;
        canvas.height = cssH * dpr;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);
      renderedRectsRef.current = [];

      if (faces.length === 0 || frameWidth <= 0 || frameHeight <= 0) {
        return;
      }

      const contained = computeContainedRect(cssW, cssH, frameWidth, frameHeight);
      const scaleX = contained.width / frameWidth;
      const scaleY = contained.height / frameHeight;

      faces.forEach((face, idx) => {
        const [rawX1, rawY1, rawX2, rawY2] = face.box;
        const x1 = mirrored ? frameWidth - rawX2 : rawX1;
        const x2 = mirrored ? frameWidth - rawX1 : rawX2;

        const drawX = contained.offsetX + x1 * scaleX;
        const drawY = contained.offsetY + rawY1 * scaleY;
        const drawW = Math.max(12, (x2 - x1) * scaleX);
        const drawH = Math.max(12, (rawY2 - rawY1) * scaleY);

        renderedRectsRef.current.push({
          id: face.id,
          x: drawX,
          y: drawY,
          w: drawW,
          h: drawH,
        });

        const isSelected = selectedFaceId === face.id || (selectedFaceId === null && idx === 0);
        const boxColor = face.uncertain
          ? "#F59E0B"
          : getEmotionColor(face.topLabel);

        // Bounding box
        ctx.lineWidth = isSelected ? 2.5 : 1.75;
        ctx.strokeStyle = boxColor;
        ctx.strokeRect(drawX, drawY, drawW, drawH);

        // Corner accents for lab precision
        const corner = Math.min(12, drawW * 0.2, drawH * 0.2);
        ctx.lineWidth = isSelected ? 3.5 : 2.5;
        ctx.beginPath();
        // Top-left
        ctx.moveTo(drawX, drawY + corner);
        ctx.lineTo(drawX, drawY);
        ctx.lineTo(drawX + corner, drawY);
        // Top-right
        ctx.moveTo(drawX + drawW - corner, drawY);
        ctx.lineTo(drawX + drawW, drawY);
        ctx.lineTo(drawX + drawW, drawY + corner);
        // Bottom-left
        ctx.moveTo(drawX, drawY + drawH - corner);
        ctx.lineTo(drawX, drawY + drawH);
        ctx.lineTo(drawX + corner, drawY + drawH);
        // Bottom-right
        ctx.moveTo(drawX + drawW - corner, drawY + drawH);
        ctx.lineTo(drawX + drawW, drawY + drawH);
        ctx.lineTo(drawX + drawW, drawY + drawH - corner);
        ctx.stroke();

        // Label badge (always readable left-to-right even when video is mirrored)
        const prefix = faces.length > 1 ? `#${idx + 1} ` : "";
        const labelText = face.uncertain
          ? `${prefix}Chưa chắc (${(face.topScore * 100).toFixed(0)}%)`
          : `${prefix}${getEmotionViLabel(face.topLabel)}: ${(face.topScore * 100).toFixed(1)}%`;

        ctx.font = '600 12px "Be Vietnam Pro", system-ui, sans-serif';
        const textWidth = ctx.measureText(labelText).width;
        const pillW = textWidth + 14;
        const pillH = 22;
        const pillX = Math.max(
          contained.offsetX,
          Math.min(drawX, contained.offsetX + contained.width - pillW)
        );
        const pillY = drawY > pillH + 6 ? drawY - pillH - 4 : drawY + 4;

        ctx.fillStyle = face.uncertain ? "rgba(245, 158, 11, 0.94)" : "rgba(11, 18, 32, 0.88)";
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 6);
        ctx.fill();

        ctx.strokeStyle = boxColor;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = face.uncertain ? "#0B1220" : "#F1F5F9";
        ctx.textBaseline = "middle";
        ctx.fillText(labelText, pillX + 7, pillY + pillH / 2 + 0.5);
      });
    };

    draw();

    const observer = new ResizeObserver(() => draw());
    observer.observe(parent);
    return () => observer.disconnect();
  }, [faces, frameWidth, frameHeight, mirrored, selectedFaceId]);

  const handleClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || renderedRectsRef.current.length <= 1) return;
    const rect = canvas.getBoundingClientRect();
    const clickX = event.clientX - rect.left;
    const clickY = event.clientY - rect.top;

    const hit = renderedRectsRef.current.find(
      (item) =>
        clickX >= item.x &&
        clickX <= item.x + item.w &&
        clickY >= item.y &&
        clickY <= item.y + item.h
    );
    if (hit) {
      onSelectFace(hit.id);
    }
  };

  return (
    <canvas
      ref={canvasRef}
      onClick={handleClick}
      aria-label="Lớp hiển thị khung khuôn mặt và nhãn cảm xúc"
      className={`absolute inset-0 h-full w-full ${
        faces.length > 1 ? "cursor-pointer" : "pointer-events-none"
      }`}
    />
  );
}
