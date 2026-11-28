from typing import Optional

import cv2
import numpy as np

PREPROCESS_MODES = ("lab_clahe", "hsv_hist", "hsv_clahe", "rgb_hist", "rgb")


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Validate non-empty image array and normalize 1-channel/BGRA inputs to 3-channel uint8 BGR."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or None.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    return image


def apply_clahe_lab(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """Cân bằng sáng cục bộ (CLAHE) trên kênh Luminance (L) của không gian màu LAB.

    Args:
        image_bgr: Ảnh khuôn mặt chuẩn BGR.
        clip_limit: Ngưỡng hạn chế khuếch đại nhiễu tương phản.
        tile_grid_size: Kích thước lưới chia nhỏ ma trận điểm ảnh.

    Returns:
        Ảnh RGB đã được cân bằng độ sáng.
    """
    image_bgr = _ensure_bgr(image_bgr)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_channel)

    merged_lab = cv2.merge((cl, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)


def apply_hsv_hist_eq(image_bgr: np.ndarray) -> np.ndarray:
    """Cân bằng Histogram toàn cục trên kênh Value (V) của không gian màu HSV.

    Giữ nguyên kênh Hue (H) và Saturation (S) để tránh sai lệch màu sắc trên ảnh màu.
    """
    image_bgr = _ensure_bgr(image_bgr)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v_channel)
    merged_hsv = cv2.merge((h_channel, s_channel, v_eq))
    return cv2.cvtColor(merged_hsv, cv2.COLOR_HSV2RGB)


def apply_hsv_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """Cân bằng Histogram thích ứng cục bộ (CLAHE) trên kênh Value (V) của không gian màu HSV."""
    image_bgr = _ensure_bgr(image_bgr)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    v_eq = clahe.apply(v_channel)
    merged_hsv = cv2.merge((h_channel, s_channel, v_eq))
    return cv2.cvtColor(merged_hsv, cv2.COLOR_HSV2RGB)


def apply_rgb_hist_eq(image_bgr: np.ndarray) -> np.ndarray:
    """Cân bằng Histogram riêng lẻ trên từng kênh R, G, B (dùng để đối chứng không gian màu)."""
    image_bgr = _ensure_bgr(image_bgr)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    r_channel, g_channel, b_channel = cv2.split(rgb)
    return cv2.merge((
        cv2.equalizeHist(r_channel),
        cv2.equalizeHist(g_channel),
        cv2.equalizeHist(b_channel),
    ))


def resolve_preprocess_mode(preprocess_mode: Optional[str] = None, use_clahe: bool = True) -> str:
    """Chuẩn hóa tên chế độ tiền xử lý, giữ tương thích ngược với cờ use_clahe."""
    if preprocess_mode is not None:
        if preprocess_mode not in PREPROCESS_MODES:
            raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}. Choose from {PREPROCESS_MODES}")
        return preprocess_mode
    return "lab_clahe" if use_clahe else "rgb"


def preprocess_mode_from_config(
    config: dict,
    explicit_mode: Optional[str] = None,
    explicit_clahe: Optional[bool] = None,
) -> str:
    """Đọc chế độ tiền xử lý ưu tiên tham số CLI rồi đến training_config.json."""
    if explicit_mode is not None:
        return resolve_preprocess_mode(explicit_mode)
    if explicit_clahe is not None:
        return "lab_clahe" if explicit_clahe else "rgb"
    saved_mode = config.get("preprocess_mode")
    if saved_mode is not None:
        return resolve_preprocess_mode(saved_mode)
    return "rgb" if config.get("no_clahe", False) else "lab_clahe"


def dynamic_gamma_correction(image_bgr: np.ndarray) -> np.ndarray:
    """Tự động tính toán gamma dựa trên độ sáng trung bình để phục hồi ảnh quá tối hoặc cháy sáng.

    Args:
        image_bgr: Ảnh khuôn mặt chuẩn BGR.

    Returns:
        Ảnh BGR sau khi điều chỉnh gamma.
    """
    image_bgr = _ensure_bgr(image_bgr)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Clamp mean into [1, 254] so solid-black (0) and solid-white (255) never flip log sign
    mean_brightness = float(np.clip(np.mean(gray), 1.0, 254.0))

    # Ảnh tối (mean < 128) dùng gamma < 1; ảnh cháy (mean > 128) dùng gamma > 1
    gamma = np.log(128.0 / 255.0) / np.log(mean_brightness / 255.0)
    gamma = float(np.clip(gamma, 0.4, 2.5))

    table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image_bgr, table)


def preprocess_face(
    image_bgr: np.ndarray,
    use_gamma: bool = False,
    clip_limit: float = 2.0,
    mode: str = "lab_clahe",
    tile_grid_size: tuple = (8, 8),
) -> np.ndarray:
    """Pipeline tiền xử lý khuôn mặt hỗ trợ Dynamic Gamma và cân bằng Histogram trên LAB / HSV / RGB.

    Args:
        image_bgr: Ảnh khuôn mặt chuẩn BGR.
        use_gamma: Có áp dụng dynamic gamma correction trước cân bằng sáng hay không.
        clip_limit: Ngưỡng CLAHE (cho lab_clahe và hsv_clahe).
        mode: Một trong ('lab_clahe', 'hsv_hist', 'hsv_clahe', 'rgb_hist', 'rgb').
        tile_grid_size: Kích thước lưới CLAHE.

    Returns:
        Ảnh RGB đã được chuẩn hóa ánh sáng.
    """
    resolved = resolve_preprocess_mode(mode)
    image_bgr = _ensure_bgr(image_bgr)
    if use_gamma:
        image_bgr = dynamic_gamma_correction(image_bgr)
    if resolved == "lab_clahe":
        return apply_clahe_lab(image_bgr, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    if resolved == "hsv_hist":
        return apply_hsv_hist_eq(image_bgr)
    if resolved == "hsv_clahe":
        return apply_hsv_clahe(image_bgr, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    if resolved == "rgb_hist":
        return apply_rgb_hist_eq(image_bgr)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
