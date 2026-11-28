# Nhận Diện Cảm Xúc Khuôn Mặt Trong Điều Kiện Ánh Sáng Phức Tạp (FER Lab)

Dự án môn Học sâu khảo sát bài toán phân loại 7 biểu cảm khuôn mặt (**Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**) trên tập **FER-2013**, đánh giá ảnh hưởng của tiền xử lý **CLAHE trên kênh sáng L (LAB)** và **tăng cường dữ liệu ánh sáng**, đồng thời so sánh đánh đổi giữa chất lượng dự đoán và tốc độ suy luận của **EmotionCNN** (CNN tự thiết kế) và **ResNet-50**.

**Nguyên tắc thực nghiệm:** Cả hai kiến trúc đều khởi tạo trọng số ngẫu nhiên (`weights=None`, huấn luyện từ đầu, không nạp trọng số pretrained ImageNet). Chọn cấu hình dựa trên tập `val` và chỉ dùng tập `test` cho báo cáo cuối cùng. Các checkpoint cũ ở thư mục `weights/` gốc thuộc thử nghiệm transfer learning trước đây và được tách riêng khỏi kết quả huấn luyện từ đầu.

---

## 1. Cấu trúc dự án

```text
fer_project/
├── data/                        # Bộ ảnh FER-2013 (không push lên Git; chỉ cần khi train/evaluate)
│   ├── train/                   # 28.709 ảnh (7 lớp)
│   ├── val/                     # 3.589 ảnh (7 lớp)
│   └── test/                    # 3.589 ảnh (7 lớp)
├── frontend/                    # Giao diện web FER Lab (React + TypeScript + Vite)
│   ├── scripts/sync-reports.mjs # Đồng bộ báo cáo từ reports/ sang frontend/public/reports/
│   └── src/
├── reports/                     # Báo cáo thực nghiệm, kiểm toán trùng lặp, benchmark GPU, biểu đồ
│   ├── ket_qua_va_thao_luan.html
│   ├── duplicate_audit.json
│   ├── test_sans_cross_split_duplicates.csv
│   ├── benchmark_20261125_233558_256881.csv
│   └── figures/
├── src/
│   ├── logging_utils.py         # Chuẩn hóa logging, đọc JSON/checkpoint an toàn, fallback CPU/CUDA
│   ├── preprocessing.py         # Tiền xử lý: LAB CLAHE, HSV Histogram/CLAHE, RGB Histogram, Dynamic Gamma
│   ├── dataset.py               # Quét dữ liệu (tránh trùng thư mục số), Albumentations, DataLoader seed
│   ├── model.py                 # EmotionCNN (4 khối tích chập) và ResNet-50 (weights=None)
│   ├── train.py                 # Huấn luyện Focal Loss/CE, AdamW, CosineAnnealingLR, AMP, --resume
│   ├── evaluate.py              # Đánh giá 4 điều kiện (clean, dark, bright, shadow), TTA, xuất báo cáo
│   ├── prediction.py            # Dự đoán softmax/TTA và làm mượt nhãn EMA theo từng khuôn mặt
│   ├── inference.py             # Demo OpenCV + MediaPipe 0.10.21 qua webcam/video
│   ├── api_server.py            # HTTP JSON inference API cho giao diện FER Lab (CORS localhost, cache)
│   ├── benchmark.py             # Đo số tham số, kích thước checkpoint và độ trễ GPU (batch 1, FP32)
│   └── plot_clahe.py            # Vẽ hình minh họa ảnh & histogram RGB / HSV / LAB
├── tests/                       # Bộ kiểm thử Python (31 bài test: unit + edge cases + API integration)
├── weights/                     # Lưu training_config.json, training_history.json, test_metrics.json
│   ├── cnn_baseline/            # CNN Baseline 30 epoch (RGB gốc, augmentation cơ bản)
│   ├── cnn_hsv_hist_30ep/       # CNN HSV Histogram 30 epoch (Histogram toàn cục kênh V)
│   ├── cnn_clahe_only_30ep/     # CNN LAB CLAHE 30 epoch (CLAHE cục bộ kênh L — mặc định demo)
│   ├── cnn_scratch/             # CNN Full 30 epoch (LAB CLAHE + augmentation ánh sáng)
│   └── resnet50_scratch/        # ResNet-50 Full 30 epoch (LAB CLAHE + augmentation ánh sáng)
├── .env.example                 # Mẫu biến môi trường cho API / đường dẫn checkpoint
├── start-fer-lab.ps1            # Script khởi chạy trọn bộ FER Lab (đồng bộ báo cáo + API + Frontend)
└── requirements.txt
```

---

## 2. Khởi chạy nhanh từ một bản clone mới (Windows PowerShell)

> **Lưu ý khi clone về để chạy Demo và xem Kết quả:**
> - **Không cần** tải bộ ảnh `data/` (35.887 ảnh) nếu chỉ chạy demo webcam/video và xem trang Kết quả.
> - **Cần** đặt tệp trọng số `.pth` đã huấn luyện (tải từ **GitHub Release** hoặc thư mục Google Drive của nhóm, vì `*.pth` bị chặn trong `.gitignore`).

### Bước 1: Clone repo và cài đặt môi trường Python 3.11 + Frontend
Yêu cầu **Python 3.11 (64-bit)** (bắt buộc cho `mediapipe==0.10.21` legacy `mp.solutions`) và **Node.js 18+**.

```powershell
git clone https://github.com/khanh-103973/Fer_2013-dataset.git
cd Fer_2013-dataset

# 1. Tạo và kích hoạt môi trường ảo Python 3.11
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Cài PyTorch hỗ trợ CUDA trước (nếu có GPU NVIDIA; bỏ qua nếu chạy CPU)
.\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Cài thư viện Python
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Cài thư viện Frontend
npm --prefix frontend install
```

### Bước 2: Đặt tệp trọng số đã huấn luyện (`.pth`)
Các tệp `training_config.json` đi kèm đã có sẵn trong Git. Đặt tệp trọng số `.pth` tải từ Release/Drive vào đúng đường dẫn sau:

| Mô hình | Đường dẫn đặt tệp `.pth` | Kích thước | Vai trò |
| :--- | :--- | :---: | :--- |
| **CNN CLAHE-only** *(mặc định)* | `weights/cnn_clahe_only_30ep/best_emotion_model.pth` | 4,63 MiB | Mặc định trên FER Lab Demo (chọn theo validation) |
| **ResNet-50 Full** *(tùy chọn)* | `weights/resnet50_scratch/best_emotion_model.pth` | 94,01 MiB | Tùy chọn chuyển kiến trúc trên FER Lab Demo |

*(Nếu chỉ có `weights/cnn_scratch/best_emotion_model.pth`, API sẽ tự động dùng làm fallback. Nếu chưa đặt `.pth`, giao diện vẫn mở được trang **Kết quả** và chế độ minh họa, nhưng suy luận thật sẽ trả `404 MISSING_CHECKPOINT`.)*

### Bước 3: Khởi chạy FER Lab (Web Demo + Trang Kết quả)
```powershell
.\start-fer-lab.ps1
```
Script tự động:
1. Đồng bộ báo cáo từ `reports/` sang `frontend/public/reports/` (`npm run sync-reports`, tự bỏ bản cũ 10 epoch).
2. Khởi chạy API suy luận Python tại `http://127.0.0.1:8000` (có thể tùy chỉnh qua `.env` theo mẫu `.env.example`, ưu tiên GPU CUDA nếu có, mặc định nạp CNN CLAHE-only và tự fallback CPU khi không có GPU).
3. Khởi chạy giao diện web tại `http://localhost:5173` hỗ trợ đủ 3 nguồn đầu vào (**Webcam**, **Video có sẵn**, **Ảnh tĩnh** kèm fallback tầm xa cho ảnh nhóm/ảnh chụp xa). Bấm `Ctrl + C` trong PowerShell để dừng sạch cả frontend lẫn API.

---

## 3. Chạy kiểm thử và build kiểm chứng

```powershell
# Kiểm thử Python (31 bài test: API, bảo mật/CORS, xử lý ảnh RGB/HSV/LAB, biên & tích hợp)
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# Kiểm thử Frontend (16 bài test) và build production
npm --prefix frontend test
npm --prefix frontend run build
```

---

## 4. Tóm tắt kết quả thực nghiệm đã đo (30 epoch, train từ đầu)

Chi tiết đầy đủ nằm tại `reports/ket_qua_va_thao_luan.html`, `reports/test_sans_cross_split_duplicates.csv`, `reports/duplicate_audit.json` và `reports/benchmark_20261125_233558_256881.csv`.

### 4.1. Đánh giá trên toàn bộ tập Test FER-2013 (`n = 3.589`, Accuracy / Macro-F1 %)

Các biến đổi mô phỏng được áp dụng **trước** tiền xử lý: `dark` (×0,45), `bright` (×1,65 và cắt ở 255), `shadow` (nửa trái ×0,35).

| Cấu hình | `clean` | `dark` | `bright` | `shadow` |
| :--- | :---: | :---: | :---: | :---: |
| **CNN Baseline (`rgb`)** (`weights/cnn_baseline`) | 57,12 / 53,91 | 49,74 / 45,34 | **45,53 / 42,56** | 46,92 / 46,33 |
| **CNN HSV Histogram (`hsv_hist`)** (`weights/cnn_hsv_hist_30ep`) | **58,12 / 55,97** | **58,21 / 56,06** | 42,85 / 39,29 | 48,48 / 46,28 |
| **CNN LAB CLAHE (`lab_clahe`)** (`weights/cnn_clahe_only_30ep`) | 57,23 / 54,51 | 52,97 / 47,84 | 39,31 / 37,95 | **52,13 / 48,88** |
| **CNN Full** (`weights/cnn_scratch`) | 41,35 / 33,59 | 40,93 / 30,52 | 35,53 / 30,60 | 37,09 / 31,67 |
| **ResNet-50 Full** (`weights/resnet50_scratch`) | 42,35 / 34,93 | 42,91 / 35,11 | 34,75 / 27,40 | 26,66 / 24,62 |

- **Sau khi lọc 314 ảnh test trùng nguyên pixel với train/val** (`n = 3.275`):
  - **CNN HSV Histogram** so với Baseline: `clean` **+1,46** (`52,19%`), `dark` **+9,83** (`52,32%`), `bright` −3,28 (`36,35%`), `shadow` −0,88 (`42,82%`).
  - **CNN LAB CLAHE** so với Baseline: `clean` −0,42 (`50,31%`), `dark` **+1,45** (`43,94%`), `bright` −4,69 (`34,94%`), `shadow` **+1,26** (`44,96%`).
- **Tác động TTA trên Validation (`n = 3.589`)**: TTA tăng macro-F1 trên cả 4 điều kiện cho **CNN HSV Histogram** (TB `47,26%` → `48,04%`), **CNN Baseline** (`45,36%` → `46,27%`) và **ResNet-50 Full**; còn trên **CNN LAB CLAHE**, TTA giảm nhẹ ở 3 điều kiện sáng bất lợi (`47,00%` → `46,83%`).

### 4.2. Benchmark độ trễ suy luận GPU (RTX 3050 Laptop GPU, FP32, batch 1, 224×224)

| Kiến trúc | Số tham số | Kích thước `.pth` | Độ trễ (TTA Tắt) | Độ trễ (TTA Bật) |
| :--- | :---: | :---: | :---: | :---: |
| **EmotionCNN** | 1.207.015 | 4,629 MiB | 2,592 ms/khuôn mặt | 4,282 ms/khuôn mặt |
| **ResNet-50** | 24.561.735 | 94,009 MiB | 5,604 ms/khuôn mặt | 11,179 ms/khuôn mặt |

---

## 5. Lệnh tái lập huấn luyện, đánh giá, benchmark và demo CLI

### Chuẩn bị dữ liệu (chỉ cần khi huấn luyện hoặc đánh giá lại)
Đặt bộ ảnh FER-2013 vào `data/train/`, `data/val/` và `data/test/` với 7 thư mục con (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`). Nhãn số FER-2013 (`0..6`) được ánh xạ tự động và ưu tiên thư mục tên lớp khi có cả hai bản.

### Huấn luyện 5 cấu hình từ đầu (30 epoch, seed 42, RTX 3050)
```powershell
# 1. CNN Baseline (RGB gốc, augmentation cơ bản)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --no_clahe --augmentation basic --weights_dir weights/cnn_baseline

# 2. CNN HSV Histogram (cân bằng Histogram toàn cục kênh V, augmentation cơ bản)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --augmentation basic --preprocess_mode hsv_hist --weights_dir weights/cnn_hsv_hist_30ep

# 3. CNN LAB CLAHE (CLAHE cục bộ kênh L, augmentation cơ bản)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --augmentation basic --weights_dir weights/cnn_clahe_only_30ep

# 4. CNN Full (LAB CLAHE + augmentation ánh sáng)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --weights_dir weights/cnn_scratch

# 5. ResNet-50 Full (LAB CLAHE + augmentation ánh sáng)
.\venv\Scripts\python.exe -u -m src.train --model resnet50 --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --weights_dir weights/resnet50_scratch
```
*(Nếu lượt train bị gián đoạn, thêm `--resume weights/<ten_thu_muc>/training_checkpoint.pth` để tiếp tục.)*

### Đánh giá 4 điều kiện ánh sáng, Benchmark & Vẽ Histogram RGB / HSV / LAB
```powershell
# Đánh giá trên tập test (ví dụ CNN HSV Histogram)
.\venv\Scripts\python.exe -m src.evaluate --model cnn --weights weights/cnn_hsv_hist_30ep/best_emotion_model.pth --split test --device cuda --conditions clean dark bright shadow --output reports/test_cnn_hsv_hist_30ep

# Benchmark độ trễ phân loại trên GPU
.\venv\Scripts\python.exe -m src.benchmark

# Vẽ minh họa ảnh & so sánh 5 chế độ xử lý ảnh (RGB / RGB Hist / HSV Hist / HSV CLAHE / LAB CLAHE)
.\venv\Scripts\python.exe -m src.plot_clahe --image data/test/happy/32307.png --compare_spaces
```

### Demo trực tiếp bằng cửa sổ OpenCV (không cần Frontend)
```powershell
.\venv\Scripts\python.exe -m src.inference --source 0 --weights weights/cnn_clahe_only_30ep/best_emotion_model.pth --emotion_threshold 0.45 --smoothing_alpha 0.4
```
