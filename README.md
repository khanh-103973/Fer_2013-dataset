# Nhận Diện Cảm Xúc Khuôn Mặt Trong Điều Kiện Ánh Sáng Phức Tạp (FER Project)

Dự án khảo sát phân loại 7 biểu cảm khuôn mặt (**Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**) và ảnh hưởng của tiền xử lý, augmentation trong điều kiện ánh sáng thay đổi. Hiệu quả cần được xác nhận bằng kết quả validation/test và thử nghiệm webcam thực tế.

**Hướng triển khai hiện tại:** so sánh CNN tự thiết kế và ResNet-50, cả hai huấn luyện từ đầu với trọng số ngẫu nhiên. Các checkpoint cũ trong thư mục `weights/` gốc thuộc thử nghiệm transfer learning trước đây; không dùng chúng để báo cáo kết quả train từ đầu. Dữ liệu ảnh và trọng số pretrained là hai thành phần độc lập: dùng FER2013 không có nghĩa dùng mô hình đã train sẵn.

---

## 1. Điểm nổi bật về mặt kỹ thuật

- **Chuẩn hóa chiếu sáng thích ứng (Adaptive Illumination Normalization):**
  - Chuyển đổi sang không gian màu **LAB** và áp dụng **CLAHE** trên kênh độ sáng *L* (*Luminance*), bảo toàn màu sắc tự nhiên và chi tiết biểu cảm của mắt/miệng.
  - Tùy chọn **Dynamic Gamma Correction** tự động bù sáng dựa trên cường độ chiếu sáng trung bình của khuôn mặt.
- **Data Augmentation mô phỏng nhiễu sáng:**
  - Tích hợp `Albumentations` với các phép biến đổi: `RandomShadow`, `RandomBrightnessContrast`, `ColorJitter`, `CoarseDropout`.
- **Mô hình học sâu mạnh mẽ:**
  - **CNN tự thiết kế:** 4 khối, mỗi khối gồm 2 convolution + BatchNorm + ReLU và max pooling; global average pooling và tầng phân loại 7 lớp.
  - **ResNet-50:** dùng kiến trúc có sẵn, khởi tạo ngẫu nhiên (`weights=None`), thay tầng phân loại để nhận diện 7 biểu cảm.
  - Cả hai đều được huấn luyện từ đầu, không tải trọng số ImageNet. Chuẩn hóa ảnh bằng các hằng số mean/std không phải là nạp trọng số pretrained.
  - Tích hợp **Focal Loss** và **Weighted Cross-Entropy** để hỗ trợ huấn luyện dữ liệu mất cân bằng (như lớp *Disgust* ít ảnh).
- **Phát hiện khuôn mặt tốc độ cao:**
  - Tích hợp **MediaPipe Face Detection**; FPS cần đo trên phần cứng và cấu hình demo thực tế.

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
│   ├── model.py                # CNN tự thiết kế và ResNet-50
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

Sau khi chốt nguồn dữ liệu, dùng cùng dữ liệu và cấu hình để train hai mô hình **lần lượt**:

```bash
python -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2
python -m src.train --model resnet50 --data_dir data --epochs 30 --batch_size 16 --lr 1e-3 --device cuda --num_workers 2
```

Với RTX 3050 4 GB, dùng `--batch_size 16 --num_workers 2 --device cuda`. Mixed precision được bật mặc định trên CUDA. Hai lượt train lưu riêng tại `weights/cnn_scratch/` và `weights/resnet50_scratch/`. Mỗi epoch lưu mô hình tốt nhất, mô hình cuối, `training_history.json` và checkpoint chứa optimizer để tiếp tục lượt train từ đầu đã bị ngắt:

```powershell
.\venv\Scripts\python.exe -u -m src.train --model cnn --data_dir data --epochs 30 --batch_size 16 --num_workers 2 --device cuda --resume weights/cnn_scratch/training_checkpoint.pth
```

Khi có `data/test/`, mô hình tốt nhất được đánh giá sau khi train xong; kết quả lưu trong `test_metrics.json` ở thư mục riêng của từng mô hình. Không tiếp tục checkpoint cũ có nguồn gốc pretrained trong thí nghiệm train từ đầu. Code sẽ từ chối ghi đè một lượt train đã có nếu chưa chỉ định `--resume`.

### Các tùy chọn cấu hình:
- `--epochs`: Số lượng epoch (mặc định: `30`).
- `--batch_size`: Kích thước batch (mặc định: `32`).
- `--model`: `cnn` hoặc `resnet50` (mặc định `resnet50`); cả hai khởi tạo ngẫu nhiên.
- `--lr`: Tốc độ học khởi tạo (mặc định: `0.001`). Cần điều chỉnh trên validation, không mặc định coi đây là giá trị tối ưu.
- `--loss_type`: Hàm mất mát: `focal` (khuyến nghị cho dữ liệu lệch), `weighted_ce`, hoặc `ce`.
- `--no_clahe`: Bỏ qua CLAHE nếu muốn so sánh baseline.
- `--use_gamma`: Bật thêm Dynamic Gamma Correction trong pipeline.
- `--weights_dir`: Thư mục lưu checkpoint, mặc định `weights/<model>_scratch/`. Trọng số tốt nhất có tên `best_emotion_model.pth`.

---

## 6. Chạy thử nghiệm thời gian thực (`src/inference.py`)

Mặc định webcam và đánh giá đọc `weights/resnet50_scratch/best_emotion_model.pth`; thêm `--model cnn` để chọn `weights/cnn_scratch/best_emotion_model.pth`. Nếu thiếu file, chương trình yêu cầu cung cấp trọng số. Chỉ dùng `--allow_untrained` để kiểm thử camera; chế độ này hiển thị `UNTRAINED DEMO`.

Nếu gặp `AttributeError: module 'mediapipe' has no attribute 'solutions'`, kích hoạt `venv` Python 3.11 rồi chạy lại `python -m pip install -r requirements.txt` để cài phiên bản tương thích.

### Chạy trực tiếp qua Webcam:
```bash
python -m src.inference --source 0 --weights weights/cnn_scratch/best_emotion_model.pth
```

### Chạy trên video có sẵn:
```bash
python -m src.inference --source path/to/video.mp4 --weights weights/resnet50_scratch/best_emotion_model.pth
```

### Tùy chọn bổ sung:
- `--use_gamma`: Bật dynamic gamma correction khi camera hoạt động ở phòng quá tối hoặc bị ngược sáng mạnh.
- `--min_confidence`: Ngưỡng độ tin cậy của thuật toán phát hiện khuôn mặt MediaPipe (mặc định: `0.6`).
- `--device`: Chỉ định `cuda` hoặc `cpu`.

### Demo FER2013 ổn định hơn

Ảnh webcam được chuyển sang mức xám mặc định để khớp dữ liệu FER2013. Dùng `--no-grayscale` nếu mô hình được train trên ảnh màu. Kích thước ảnh, CLAHE và gamma được đọc từ `training_config.json` bên cạnh checkpoint, có thể ghi đè qua CLI.

```powershell
.\venv\Scripts\python.exe -m src.inference --source 0 --weights weights/cnn_scratch/best_emotion_model.pth --emotion_threshold 0.45 --smoothing_alpha 0.4
```

- `--smoothing_alpha 0.4`: làm mượt xác suất theo khung mặt, giảm nhãn nhảy; `1` để tắt. Việc làm mượt có độ trễ và có thể ghép nhầm khi nhiều khuôn mặt giao nhau.
- `--emotion_threshold 0.45`: hiện `Chua chac` khi điểm lớn nhất thấp hơn ngưỡng. Điểm softmax chưa được hiệu chỉnh, không phải xác suất dự đoán chắc chắn đúng.
- `--tta`: lấy trung bình dự đoán ảnh gốc và ảnh lật ngang, cần hai lượt qua mô hình. Chỉ bật sau khi so sánh validation và FPS; không đảm bảo luôn tăng accuracy.
- `--use_gamma`: bật sửa sáng gamma. Nên khớp cấu hình huấn luyện, không tự ý bật cho mọi checkpoint.

## 7. Đánh giá chất lượng và thử nghiệm so sánh

Công cụ đánh giá xuất accuracy, macro-F1, precision/recall/F1 từng lớp, confusion matrix, dự đoán từng ảnh và biểu đồ train. Báo cáo ghi mã SHA-256 của checkpoint để truy vết đúng phiên bản. Mỗi lần chạy cần một thư mục đầu ra mới.

Khi đánh giá mô hình train từ đầu, luôn thêm `--weights weights/cnn_scratch/best_emotion_model.pth` hoặc `--weights weights/resnet50_scratch/best_emotion_model.pth` vào các lệnh dưới đây. Kiến trúc được đọc tự động từ `training_config.json`; nếu file cấu hình không đi kèm thì cần truyền `--model cnn` hoặc `--model resnet50`.

```powershell
# Validation trong quá trình chọn cấu hình
.\venv\Scripts\python.exe -m src.evaluate --split val --device cuda --output reports/val-original
.\venv\Scripts\python.exe -m src.evaluate --split val --device cuda --tta --output reports/val-tta

# Stress test: thay đổi ánh sáng trước bước tiền xử lý
.\venv\Scripts\python.exe -m src.evaluate --split val --device cuda --conditions clean dark bright shadow --output reports/val-lighting

# Test cuối cùng, sau khi đã chốt cấu hình
.\venv\Scripts\python.exe -m src.evaluate --split test --device cuda --output reports/final-test
```

Chỉ so sánh hai cấu hình khi dùng cùng checkpoint đã cố định và cùng tập ảnh. Chờ lượt train hoàn tất hoặc sao chép checkpoint cùng `training_config.json` sang thư mục riêng trước khi so sánh; checkpoint tốt nhất có thể được thay thế trong lúc train.

Các điều kiện giả lập: `dark` nhân điểm ảnh với 0.45; `bright` nhân với 1.65 và cắt về [0,255]; `shadow` nhân nửa trái với 0.35. Kết quả này đo độ bền trên biến đổi tổng hợp, không thay thế kiểm thử webcam trong ánh sáng thực. `--samples_per_class 2` chỉ dùng kiểm tra nhanh công cụ, không dùng số liệu đó làm kết quả báo cáo.

Để tách đóng góp của từng thành phần, các lượt train mới có thể dùng:

```powershell
# Baseline: flip cơ bản, không CLAHE
.\venv\Scripts\python.exe -m src.train --epochs 30 --batch_size 16 --num_workers 2 --device cuda --augmentation basic --no_clahe --weights_dir weights/baseline
# Chỉ thêm CLAHE
.\venv\Scripts\python.exe -m src.train --epochs 30 --batch_size 16 --num_workers 2 --device cuda --augmentation basic --weights_dir weights/clahe
# CLAHE + augmentation ánh sáng: cấu hình lượt train ban đầu
```

Giữ cùng seed, loss, số epoch và tập dữ liệu để so sánh. Không chạy thêm các lượt train này đồng thời với lượt hiện tại trên GPU 4 GB.
