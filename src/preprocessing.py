import cv2
import numpy as np


def apply_clahe_lab(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """Cân bằng sáng cục bộ trên kênh Luminance (L) của không gian màu LAB.

    Args:
        image_bgr: Ảnh khuôn mặt chuẩn BGR.
        clip_limit: Ngưỡng hạn chế khuếch đại nhiễu tương phản.
        tile_grid_size: Kích thước lưới chia nhỏ ma trận điểm ảnh.

    Returns:
        Ảnh RGB đã được cân bằng độ sáng.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_channel)

    merged_lab = cv2.merge((cl, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)


def dynamic_gamma_correction(image_bgr: np.ndarray) -> np.ndarray:
    """Tự động tính toán gamma dựa trên độ sáng trung bình để phục hồi ảnh quá tối hoặc cháy sáng.

    Args:
        image_bgr: Ảnh khuôn mặt chuẩn BGR.

    Returns:
        Ảnh BGR sau khi điều chỉnh gamma.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))

    # Tính toán gamma: ảnh tối (mean < 128) dùng gamma < 1, ảnh cháy (mean > 128) dùng gamma > 1
    gamma = np.log(128.0 / 255.0) / np.log(mean_brightness / 255.0 + 1e-6)
    gamma = float(np.clip(gamma, 0.4, 2.5))

    table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image_bgr, table)


def preprocess_face(image_bgr: np.ndarray, use_gamma: bool = False, clip_limit: float = 2.0) -> np.ndarray:
    """Pipeline tiền xử lý khuôn mặt kết hợp dynamic gamma và CLAHE.

    Args:
        image_bgr: Ảnh khuôn mặt chuẩn BGR.
        use_gamma: Có áp dụng dynamic gamma correction trước CLAHE hay không.
        clip_limit: Ngưỡng CLAHE.

    Returns:
        Ảnh RGB đã được chuẩn hóa ánh sáng.
    """
    if use_gamma:
        image_bgr = dynamic_gamma_correction(image_bgr)
    return apply_clahe_lab(image_bgr, clip_limit=clip_limit)
