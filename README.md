# Nhận Diện Cảm Xúc Khuôn Mặt Trong Điều Kiện Ánh Sáng Phức Tạp (FER Project)

Hệ thống thị giác máy tính nhận diện 7 trạng thái cảm xúc khuôn mặt (**Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**) được tối ưu hóa đặc biệt nhằm duy trì độ chính xác cao dưới các điều kiện chiếu sáng khắc nghiệt (ngược sáng, thiếu sáng, chói lóa, bóng râm che một phần khuôn mặt).

---

## 1. Điểm nổi bật về mặt kỹ thuật

- **Chuẩn hóa chiếu sáng thích ứng (Adaptive Illumination Normalization):**
  - Chuyển đổi sang không gian màu **LAB** và áp dụng **CLAHE** trên kênh độ sáng *L* (*Luminance*), bảo toàn màu sắc tự nhiên và chi tiết biểu cảm của mắt/miệng.
  - Tùy chọn **Dynamic Gamma Correction** tự động bù sáng dựa trên cường độ chiếu sáng trung bình của khuôn mặt.
- **Data Augmentation mô phỏng nhiễu sáng:**
  - Tích hợp `Albumentations` với các phép biến đổi: `RandomShadow`, `RandomBrightnessContrast`, `ColorJitter`, `CoarseDropout`.
- **Mô hình học sâu mạnh mẽ:**
  - Backbone **ResNet-50** tiền huấn luyện trên ImageNet.
  - Phân loại 2 tầng kết hợp Batch Normalization và Dropout ($p=0.4$) chống overfitting.
  - Tích hợp **Focal Loss** và **Weighted Cross-Entropy** nhằm xử lý triệt để hiện tượng mất cân bằng mẫu cảm xúc (như mẫu *Disgust* thường rất hiếm).
- **Phát hiện khuôn mặt tốc độ cao:**
  - Tích hợp **MediaPipe Face Detection** cho tốc độ xử lý real-time (>30 FPS trên GPU / laptop CPU thông dụng).

---

## 2. Cấu trúc thư mục dự án

```text
fer_project/
│
├── data/
│   ├── train/                  # Ảnh tập huấn luyện phân chia theo thư mục nhãn
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   └── val/                    # Ảnh tập kiểm thử/đánh giá
│       ├── angry/
│       └── ...
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # CLAHE (kênh LAB) & Dynamic Gamma
│   ├── dataset.py              # Data pipeline, RobustEmotionDataset & Albumentations
│   ├── model.py                # Kiến trúc ResNet-50 tinh chỉnh
│   ├── train.py                # Pipeline huấn luyện, FocalLoss & CosineAnnealingLR
│   └── inference.py            # Nhận diện webcam/video thời gian thực
│
├── weights/                    # Thư mục lưu checkpoint trọng số mô hình (.pth)
├── requirements.txt            # Danh sách thư viện cần thiết
└── README.md                   # Hướng dẫn sử dụng chi tiết
```

---

## 3. Cài đặt môi trường

Sử dụng Python 3.11 (64-bit) cho môi trường này. Dự án dùng API MediaPipe legacy `mp.solutions`, được cố định ở `mediapipe==0.10.21`.

```bash
# Di chuyển vào thư mục dự án
cd fer_project

# Tạo môi trường ảo
py -3.11 -m venv venv

# Kích hoạt môi trường ảo:
# Trên Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Trên Linux / macOS:
source venv/bin/activate

# Cài đặt các thư viện cần thiết
python -m pip install -r requirements.txt
```

> **Lưu ý với GPU (NVIDIA CUDA):**  
> Để tận dụng GPU, vui lòng cài đặt phiên bản PyTorch hỗ trợ CUDA phù hợp theo hướng dẫn tại [pytorch.org](https://pytorch.org/). Ví dụ:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

---

## 4. Chuẩn bị dữ liệu huấn luyện

Bạn có thể sử dụng các bộ dữ liệu FER phổ biến như **RAF-DB**, **AffectNet**, hoặc **FER-2013**.  
Sắp xếp ảnh theo định dạng thư mục con:

```text
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── val/
    ├── angry/
    ├── ...
    └── surprise/
```

Nhãn số FER2013 được đọc theo thứ tự: `0=angry`, `1=disgust`, `2=fear`, `3=happy`, `4=sad`, `5=surprise`, `6=neutral`. Nếu có cả thư mục số và thư mục tên của cùng lớp, chương trình chỉ đọc thư mục tên để tránh lặp dữ liệu.

---

## 5. Huấn luyện mô hình (`src/train.py`)

Chạy lệnh sau để bắt đầu huấn luyện:

```bash
python -m src.train --data_dir data --epochs 30 --batch_size 32 --lr 1e-4 --loss_type focal
```

Với RTX 3050 4 GB, dùng `--batch_size 16 --num_workers 2 --device cuda`. Mixed precision được bật mặc định trên CUDA. Mỗi epoch lưu mô hình tốt nhất, mô hình cuối, lịch sử trong `weights/training_history.json` và checkpoint chứa optimizer để tiếp tục:

```powershell
.\venv\Scripts\python.exe -u -m src.train --data_dir data --epochs 30 --batch_size 16 --num_workers 2 --device cuda --resume weights/training_checkpoint.pth
```

Khi có `data/test/`, mô hình tốt nhất được đánh giá trên tập này sau khi train xong; kết quả lưu tại `weights/test_metrics.json`.

### Các tùy chọn cấu hình:
- `--epochs`: Số lượng epoch (mặc định: `30`).
- `--batch_size`: Kích thước batch (mặc định: `32`).
- `--lr`: Tốc độ học khởi tạo (mặc định: `0.0001`).
- `--loss_type`: Hàm mất mát: `focal` (khuyến nghị cho dữ liệu lệch), `weighted_ce`, hoặc `ce`.
- `--no_clahe`: Bỏ qua CLAHE nếu muốn so sánh baseline.
- `--use_gamma`: Bật thêm Dynamic Gamma Correction trong pipeline.
- `--weights_dir`: Thư mục lưu checkpoint (mặc định: `weights/`). Trọng số tốt nhất được lưu tại `weights/best_emotion_model.pth`.

---

## 6. Chạy thử nghiệm thời gian thực (`src/inference.py`)

Nếu thiếu `weights/best_emotion_model.pth`, chương trình chỉ kiểm thử camera với tầng phân loại chưa huấn luyện; nhãn cảm xúc chưa có ý nghĩa. Hãy huấn luyện mô hình ở bước 5 hoặc cung cấp checkpoint tương thích.

Nếu gặp `AttributeError: module 'mediapipe' has no attribute 'solutions'`, kích hoạt `venv` Python 3.11 rồi chạy lại `python -m pip install -r requirements.txt` để cài phiên bản tương thích.

### Chạy trực tiếp qua Webcam:
```bash
python -m src.inference --source 0 --weights weights/best_emotion_model.pth
```

### Chạy trên video có sẵn:
```bash
python -m src.inference --source path/to/video.mp4 --weights weights/best_emotion_model.pth
```

### Tùy chọn bổ sung:
- `--use_gamma`: Bật dynamic gamma correction khi camera hoạt động ở phòng quá tối hoặc bị ngược sáng mạnh.
- `--min_confidence`: Ngưỡng độ tin cậy của thuật toán phát hiện khuôn mặt MediaPipe (mặc định: `0.6`).
- `--device`: Chỉ định `cuda` hoặc `cpu`.
