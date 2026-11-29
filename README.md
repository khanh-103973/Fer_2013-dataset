# FER Lab — Facial Expression Recognition under Varying Illumination Conditions

<div align="center">

**Nhận diện cảm xúc khuôn mặt người trong điều kiện ánh sáng phức tạp**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite%207-61DAFB?logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/Tests-31%20Python%20%2B%2016%20Frontend-2DD4BF)
![Weights](https://img.shields.io/badge/Release-v1.0--weights-success)

*So sánh xử lý ảnh **RGB / HSV Histogram / LAB CLAHE**, đánh giá độ bền chiếu sáng trên **FER-2013**, và giao diện demo thời gian thực hỗ trợ **Webcam · Video · Ảnh tĩnh**.*

</div>

---

## 1. Mô tả bài toán & Mục tiêu nghiên cứu

Hệ thống giải quyết bài toán phân loại **7 trạng thái biểu cảm khuôn mặt** (**Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**) trên bộ dữ liệu công khai **FER-2013** (28.709 ảnh train · 3.589 ảnh validation · 3.589 ảnh test), tập trung vào hai câu hỏi nghiên cứu cốt lõi:

1. **Ảnh hưởng của xử lý ảnh & tăng cường chiếu sáng:** Cân bằng Histogram trên kênh sáng **V (HSV)**, **CLAHE cục bộ** trên kênh sáng **L (LAB)** và nhóm augmentation ánh sáng tác động thế nào đến Accuracy và Macro-F1 khi ảnh bị **thiếu sáng (`dark`)**, **quá sáng bão hòa (`bright`)** hoặc **bóng che nửa mặt (`shadow`)**?
2. **Đánh đổi Chất lượng – Tốc độ:** So sánh kiến trúc **EmotionCNN** tự thiết kế (4 khối tích chập, 1,21M tham số) với **ResNet-50** (24,56M tham số) về độ chính xác, kích thước mô hình và độ trễ suy luận thực tế.

> [!IMPORTANT]
> **Nguyên tắc thực nghiệm:** Cả hai kiến trúc đều khởi tạo trọng số ngẫu nhiên (`weights=None`, huấn luyện từ đầu 30 epoch, không dùng trọng số ImageNet pretrained). Mọi quyết định chọn cấu hình demo và TTA dựa trên tập **Validation**; tập **Test** chỉ dùng cho báo cáo cuối cùng. Kết quả kiểm toán ảnh trùng xuyên tập (314 ảnh test trùng nguyên pixel với train/val) được báo cáo song song với toàn tập test.

---

## 2. Kiến trúc hệ thống

```mermaid
flowchart LR
    subgraph Input["Nguồn đầu vào (FER Lab Web / CLI)"]
        A1["Webcam trực tiếp"]
        A2["Video cục bộ (MP4/WebM)"]
        A3["Ảnh tĩnh (JPG/PNG)"]
    end

    subgraph Frontend["Frontend · React 19 + TypeScript + Vite"]
        B1["DemoPage & CameraViewport\n(Downscale ≤640px · Overlay Canvas)"]
        B2["ResultsPage & MethodsPage\n(17 báo cáo · Confusion Matrix · Curves)"]
    end

    subgraph API["Backend API · src/api_server.py (HTTP JSON)"]
        C1["Validate & Decode\n(CORS localhost · ≤8 MiB)"]
        C2["MediaPipe Face Detection\n(Short-range + Full-range fallback)"]
        C3["Chuẩn hóa ánh sáng Face ROI\n(LAB CLAHE / HSV Hist / RGB / Gamma)"]
        C4["Phân loại 7 cảm xúc\n(EmotionCNN / ResNet-50 + TTA)"]
        C5["FaceSmoother EMA\n& Ngưỡng 'Chưa chắc'"]
    end

    subgraph Offline["Pipeline Huấn luyện & Đánh giá (Offline)"]
        D1["FER-2013\n(train/val/test)"] --> D2["src/train.py\n(30ep · FocalLoss · AdamW · AMP)"]
        D2 --> D3["weights/*.pth\n& training_config.json"]
        D3 --> D4["src/evaluate.py\n(clean / dark / bright / shadow)"]
        D4 --> D5["reports/ → sync-reports"]
    end

    A1 & A2 & A3 --> B1
    B1 -- "POST /api/predict" --> C1 --> C2 --> C3 --> C4 --> C5
    C5 -- "Boxes · Softmax · Latency" --> B1
    D3 -. "Nạp checkpoint" .-> C4
    D5 -. "manifest.json" .-> B2
```

---

## 3. Kết quả thực nghiệm & Benchmark nổi bật

### 3.1. So sánh 5 cấu hình huấn luyện từ đầu (30 epoch, `224×224`, `seed=42`, `FocalLoss`)

Các biến đổi chiếu sáng mô phỏng áp dụng **trước** bước tiền xử lý: `dark` (×0,45), `bright` (×1,65 và cắt ngưỡng `[0, 255]`), `shadow` (nửa trái ×0,35). Mỗi ô biểu thị **Accuracy / Macro-F1 (%)** trên toàn bộ **3.589 ảnh Test**:

| Cấu hình mô hình | Tiền xử lý ảnh | `clean` (Gốc) | `dark` (Thiếu sáng) | `bright` (Quá sáng) | `shadow` (Bóng che) | TB 4 điều kiện |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN Baseline** | `rgb` *(không cân bằng)* | 57,12 / 53,91 | 49,74 / 45,34 | **45,53 / 42,56** | 46,92 / 46,33 | 49,83 / 47,04 |
| **CNN HSV Histogram** | `hsv_hist` *(Hist toàn cục kênh V)* | **58,12 / 55,97** | **58,21 / 56,06** | 42,85 / 39,29 | 48,48 / 46,28 | **51,92 / 49,40** |
| **CNN LAB CLAHE** | `lab_clahe` *(CLAHE cục bộ kênh L)* | 57,23 / 54,51 | 52,97 / 47,84 | 39,31 / 37,95 | **52,13 / 48,88** | 50,41 / 47,30 |
| **CNN Full** | `lab_clahe` + Lighting Aug | 41,35 / 33,59 | 40,93 / 30,52 | 35,53 / 30,60 | 37,09 / 31,67 | 38,73 / 31,60 |
| **ResNet-50 Full** | `lab_clahe` + Lighting Aug | 42,35 / 34,93 | 42,91 / 35,11 | 34,75 / 27,40 | 26,66 / 24,62 | 36,67 / 30,52 |

> [!TIP]
> **Phát hiện chính về Thị giác máy tính (khẳng định lại trên 3.275 ảnh test sau khi lọc 314 ảnh trùng xuyên tập):**
> - **Thiếu sáng toàn cục (`dark`):** `HSV Histogram (kênh V)` gần như **bất biến hoàn toàn** trước suy giảm sáng tuyến tính (**+10,72 đ%** Macro-F1 trên toàn test; **+9,83 đ%** sau lọc trùng so với Baseline).
> - **Bóng che bất đối xứng (`shadow`):** `LAB CLAHE (kênh L)` đạt cao nhất (**+2,55 đ%** toàn test; **+1,26 đ%** sau lọc trùng) nhờ cân bằng tương phản cục bộ lưới `8×8`.
> - **Quá sáng bão hòa (`bright`):** Khi pixel đã bị cắt ngưỡng tại 255 làm mất gradient vĩnh viễn, mọi phép kéo giãn histogram đều suy giảm so với Baseline (`HSV` −3,27 đ%; `LAB CLAHE` −4,61 đ%).

### 3.2. Benchmark độ trễ suy luận GPU (`NVIDIA GeForce RTX 3050 Laptop GPU`, FP32, batch 1, `224×224`)

| Kiến trúc | Số tham số | Kích thước `.pth` | Độ trễ (TTA Tắt) | Độ trễ (TTA Bật) | Tốc độ lý thuyết GPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EmotionCNN** | 1.207.015 | **4,629 MiB** | **2,592 ms/mặt** | 4,282 ms/mặt | ~385 mặt/giây |
| **ResNet-50** | 24.561.735 | 94,009 MiB | 5,604 ms/mặt | 11,179 ms/mặt | ~178 mặt/giây |

*Chi tiết đầy đủ xem tại [`reports/ket_qua_va_thao_luan.html`](reports/ket_qua_va_thao_luan.html), [`reports/test_sans_cross_split_duplicates.csv`](reports/test_sans_cross_split_duplicates.csv), [`reports/duplicate_audit.json`](reports/duplicate_audit.json) và [`reports/benchmark_20261125_233558_256881.csv`](reports/benchmark_20261125_233558_256881.csv).*

---

## 4. Minh họa trực quan

### So sánh 5 chế độ xử lý ảnh (RGB / RGB Histogram / HSV Histogram / HSV CLAHE / LAB CLAHE)
| Ảnh FER-2013 (`32307.png`) | Ảnh màu Webcam thực tế (thấy rõ RGB Hist ám màu vs HSV giữ màu) |
| :---: | :---: |
| ![So sánh xử lý ảnh FER-2013](reports/figures/compare_rgb_hsv_lab_32307_no_gamma.png) | ![So sánh xử lý ảnh Webcam màu](reports/figures/compare_rgb_hsv_lab_03_happy_49-2pct_36-3fps_no_gamma.png) |

### Ma trận nhầm lẫn & Đường cong huấn luyện (`CNN HSV Histogram 30ep`) và Demo Webcam
| Confusion Matrix — Test `clean` | Learning Curves (30 Epochs) | Ảnh chụp Demo OpenCV Webcam |
| :---: | :---: | :---: |
| ![Confusion Matrix CNN HSV Histogram](reports/test_cnn_hsv_hist_30ep/confusion_clean.png) | ![Learning Curves CNN HSV Histogram](reports/test_cnn_hsv_hist_30ep/learning_curves.png) | ![Demo Webcam Happy](reports/webcam/03_happy_49-2pct_36-3fps.png) |

---

## 5. Cài đặt & Chạy nhanh (Quick Start)

> [!NOTE]
> **Không cần tải bộ dữ liệu `data/` (35.887 ảnh)** nếu bạn chỉ chạy giao diện Demo (Webcam / Video / Ảnh tĩnh) và xem 17 báo cáo thực nghiệm.
> **Yêu cầu hệ thống:** Windows 10/11 (PowerShell), **Python 3.11 (64-bit)** *(bắt buộc đúng 3.11 cho `mediapipe==0.10.21`)*, **Node.js 20.19+ hoặc 22.12+ (LTS)** *(theo yêu cầu Vite 7)*. Hỗ trợ tự động GPU NVIDIA CUDA hoặc fallback CPU.

### Bước 1: Clone, cài môi trường và tải bộ trọng số từ GitHub Release (`v1.0-weights`)

```powershell
git clone https://github.com/khanh-103973/Fer_2013-dataset.git
cd Fer_2013-dataset

# Tạo venv Python 3.11 & cài thư viện (thêm dòng --index-url cu121 nếu có GPU NVIDIA)
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.\venv\Scripts\python.exe -m pip install -r requirements.txt
npm --prefix frontend install

# Tải và giải nén gói trọng số đã train từ GitHub Release v1.0-weights
Invoke-WebRequest -Uri "https://github.com/khanh-103973/Fer_2013-dataset/releases/download/v1.0-weights/fer_weights_v1.0.zip" -OutFile "fer_weights_v1.0.zip"
Expand-Archive -Path .\fer_weights_v1.0.zip -DestinationPath . -Force
Remove-Item .\fer_weights_v1.0.zip
```

*(Hoặc tải thủ công `fer_weights_v1.0.zip` tại tab [Releases (`v1.0-weights`)](https://github.com/khanh-103973/Fer_2013-dataset/releases/tag/v1.0-weights) rồi giải nén vào thư mục gốc repo. Nếu máy không có GPU NVIDIA, bỏ qua dòng cài `--index-url .../cu121`, `requirements.txt` sẽ tự cài bản CPU.)*

### Bước 2: Chạy trọn bộ FER Lab chỉ bằng 1 lệnh

```powershell
.\start-fer-lab.ps1
```

Mở trình duyệt tại **`http://localhost:5173`**:
- **Demo trực tiếp**: Hỗ trợ **Webcam**, **Video có sẵn** và **Ảnh tĩnh (JPG/PNG)**; mặc định nạp **CNN LAB CLAHE** (`TTA` tắt), cho phép chuyển sang **ResNet-50**, bật/tắt `TTA`, chỉnh ngưỡng `"Chưa chắc"` và làm mượt EMA.
- **Kết quả thực nghiệm**: Xem và đối chiếu 17 báo cáo đánh giá (`val`/`test`, 4 điều kiện sáng, Confusion Matrix 7×7, bảng F1 từng lớp và đường cong huấn luyện).
- **Dừng hệ thống**: Bấm **`Ctrl + C`** trong PowerShell để tắt sạch cả Frontend lẫn API Python.

---

## 6. Cấu trúc thư mục & Cấu hình môi trường

```text
fer_project/
├── .env.example                 # Mẫu biến môi trường backend (host, port, weights, device)
├── start-fer-lab.ps1            # Khởi chạy trọn bộ: đồng bộ báo cáo + API Python + Vite Frontend
├── requirements.txt             # Phụ thuộc Python 3.11 (đã loại xung đột OpenCV)
├── data/                        # [Git-ignored] Bộ ảnh FER-2013 (train/val/test — chỉ cần khi train/eval)
├── weights/                     # File JSON cấu hình/lịch sử trong Git; tệp *.pth tải từ Releases
│   ├── cnn_baseline/            # CNN Baseline 30ep (RGB gốc)
│   ├── cnn_hsv_hist_30ep/       # CNN HSV Histogram 30ep (Histogram kênh V)
│   ├── cnn_clahe_only_30ep/     # CNN LAB CLAHE 30ep (CLAHE kênh L — mặc định Demo)
│   ├── cnn_scratch/             # CNN Full 30ep (LAB CLAHE + Lighting Aug)
│   └── resnet50_scratch/        # ResNet-50 Full 30ep (LAB CLAHE + Lighting Aug)
├── src/
│   ├── logging_utils.py         # Logging chuẩn, đọc JSON/checkpoint an toàn, fallback CPU/CUDA
│   ├── preprocessing.py         # LAB CLAHE, HSV Histogram/CLAHE, RGB Histogram, Dynamic Gamma
│   ├── dataset.py               # Quét FER-2013 (tránh lặp thư mục số), Albumentations, DataLoader seed
│   ├── model.py                 # EmotionCNN (4 khối) & ResNet-50 (weights=None)
│   ├── train.py                 # Huấn luyện FocalLoss/CE, AdamW, CosineAnnealingLR, AMP, --resume
│   ├── evaluate.py              # Đánh giá clean/dark/bright/shadow, TTA, xuất metrics/CSV/PNG
│   ├── prediction.py            # Dự đoán Softmax/TTA, clip bounding box, FaceSmoother EMA
│   ├── inference.py             # Demo CLI OpenCV + MediaPipe (có fallback full-range)
│   ├── api_server.py            # HTTP JSON API (CORS localhost, giới hạn 8 MiB, LRU cache)
│   ├── benchmark.py             # Đo tham số, dung lượng checkpoint & độ trễ GPU (batch 1, FP32)
│   └── plot_clahe.py            # Xuất hình so sánh RGB / HSV / LAB & histogram kênh V/L
├── frontend/                    # React 19 + TypeScript + Tailwind v4 + Recharts + Vite 7
│   ├── .env.example             # Mẫu VITE_API_BASE_URL=http://127.0.0.1:8000
│   ├── scripts/sync-reports.mjs # Tự động đồng bộ reports/ → frontend/public/reports/
│   └── src/                     # Pages (Demo, Results, Methods), Adapters, Utils, Tests
├── reports/                     # Báo cáo thực nghiệm, kiểm toán trùng lặp, benchmark, figures, webcam
└── tests/                       # 31 bài kiểm thử Python (unit, edge cases, API integration)
```

Tùy chỉnh cổng API hoặc đường dẫn trọng số bằng cách sao chép `.env.example` → `.env` (hoặc `frontend/.env.example` → `frontend/.env`). Mọi file `.env` cục bộ đã được chặn trong `.gitignore`.

---

## 7. Kiểm thử & Tái lập thực nghiệm

### Chạy toàn bộ kiểm thử tự động & Build kiểm chứng
```powershell
# 31 bài test Python (API, bảo mật/CORS, xử lý ảnh RGB/HSV/LAB, biên & tích hợp)
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# 16 bài test Frontend (Vitest) & Build production (TypeScript strict + code splitting)
npm --prefix frontend test
npm --prefix frontend run build
```

### Huấn luyện lại 5 cấu hình từ đầu (yêu cầu bộ ảnh FER-2013 trong `data/`)
```powershell
# 1. CNN Baseline (RGB gốc, basic aug)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --no_clahe --augmentation basic --weights_dir weights/cnn_baseline

# 2. CNN HSV Histogram (Histogram toàn cục kênh V, basic aug)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --augmentation basic --preprocess_mode hsv_hist --weights_dir weights/cnn_hsv_hist_30ep

# 3. CNN LAB CLAHE (CLAHE cục bộ kênh L, basic aug)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --augmentation basic --weights_dir weights/cnn_clahe_only_30ep

# 4. CNN Full (LAB CLAHE + lighting aug)
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --weights_dir weights/cnn_scratch

# 5. ResNet-50 Full (LAB CLAHE + lighting aug)
.\venv\Scripts\python.exe -u -m src.train --model resnet50 --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2 --weights_dir weights/resnet50_scratch
```
*(Nếu bị ngắt giữa chừng, thêm `--resume weights/<thu_muc>/training_checkpoint.pth` để tiếp tục.)*

### Đánh giá 4 điều kiện sáng, Benchmark GPU, Vẽ hình so sánh & Demo OpenCV CLI
```powershell
# Đánh giá 4 điều kiện chiếu sáng trên tập test
.\venv\Scripts\python.exe -m src.evaluate --model cnn --weights weights/cnn_hsv_hist_30ep/best_emotion_model.pth --split test --device cuda --conditions clean dark bright shadow --output reports/test_cnn_hsv_hist_30ep

# Benchmark GPU (FP32, batch 1, 224x224)
.\venv\Scripts\python.exe -m src.benchmark

# Xuất hình so sánh 5 chế độ xử lý ảnh RGB / HSV / LAB
.\venv\Scripts\python.exe -m src.plot_clahe --image data/test/happy/32307.png --compare_spaces

# Chạy cửa sổ OpenCV trực tiếp không cần Frontend
.\venv\Scripts\python.exe -m src.inference --source 0 --weights weights/cnn_clahe_only_30ep/best_emotion_model.pth --emotion_threshold 0.45 --smoothing_alpha 0.4
```

---

## 8. Giới hạn & Phạm vi kết luận

- **Ánh sáng mô phỏng vs. ánh sáng thực:** Các chỉ số định lượng `dark`, `bright`, `shadow` phản ánh độ bền trên biến đổi tổng hợp của ảnh FER-2013, không thay thế hoàn toàn phép đo trong môi trường phòng thực tế.
- **Khoảng cách miền dữ liệu (Domain Gap):** Ảnh FER-2013 là ảnh mức xám `48×48` đã cắt sẵn khuôn mặt, trong khi ảnh webcam là ảnh màu độ phân giải cao phụ thuộc góc nhìn và bộ phát hiện mặt MediaPipe.
- **Tái lập thống kê:** Mỗi cấu hình được huấn luyện 1 lượt với `seed=42`; chưa đo độ lệch chuẩn qua nhiều seed độc lập. Các lớp mất cân bằng mạnh (như `Fear` và `Disgust`) vẫn còn tỷ lệ nhầm lẫn cao hơn `Happy`/`Surprise`.
