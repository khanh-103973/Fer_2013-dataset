# FER Lab — Tài liệu thiết kế UI/UX & Kiến trúc Frontend

## 1. Hệ thống màu sắc & Kiểu chữ (Phòng thí nghiệm hiện đại)

| Vai trò | Giá trị | Ghi chú sử dụng |
|---|---|---|
| Nền chính (`lab-bg`) | `#0B1220` | Tương phản cao khi chiếu máy chiếu lớp học |
| Bề mặt card / sidebar (`lab-surface`) | `#111C2E` | Bề mặt các khối thông tin và điều hướng |
| Bề mặt lồng (`lab-elevated` / input) | `#0B1220` / `#17253B` | Vùng xem trước 16:9, ô nhập liệu, ô ma trận |
| Viền (`lab-border`) | `#253349` | Đường viền 1px tách khối rõ ràng |
| Chữ chính (`lab-text`) | `#F1F5F9` | Độ tương phản cao |
| Chữ phụ (`lab-muted`) | `#94A3B8` | Nhãn phụ, chú thích kỹ thuật |
| Hành động chính / Lần chạy A (`lab-accent`) | `#2DD4BF` | Nút chính, trạng thái kết nối, cột A |
| Lần chạy B (`lab-sky`) | `#38BDF8` | Cột B đối chiếu cố định |
| Cảnh báo / Chưa chắc (`lab-amber`) | `#F59E0B` | Trạng thái “Chưa chắc”, “Kiểm thử nhanh”, “Dữ liệu minh họa” |
| Lỗi cần xử lý (`lab-danger`) | `#EF4444` | Quyền bị từ chối, thiếu checkpoint, video lỗi |

- **Font chữ:** `Be Vietnam Pro` (fallback system sans-serif), `JetBrains Mono` cho SHA-256.
- **Số liệu:** Dùng `font-variant-numeric: tabular-nums` cho toàn bộ FPS, xác suất %, Accuracy, Macro-F1, số mẫu và ô ma trận nhầm lẫn.

---

## 2. Wireframe 3 màn hình (Desktop 1440 px & Mobile 390 px)

### 2.1. Màn hình Demo trực tiếp (`/`)

**Desktop 1440 px (`Sidebar 224 px` + `Main ~1216 px`, lề 24–32 px, khoảng cách khối 20 px):**
```text
+----------------+--------------------------------------------------------------+
| FER Lab        | Nhận diện biểu cảm khuôn mặt          [● Đã kết nối / ... ] |
| Ánh sáng...    | Thử nghiệm với webcam hoặc video                             |
|                +--------------------------------------+-----------------------+
| > Demo         | [Webcam] [Video có sẵn] [Lật gương]  | Kết quả dự đoán       |
|   Kết quả      | [Bật camera / Dừng camera]           | Nhãn dẫn đầu / Điểm   |
|   Phương pháp  | +----------------------------------+ | 7 thanh ngang 7 lớp   |
|                | |                                  | +-----------------------+
|                | |      Khung xem trước 16:9        | | Cấu hình mô hình      |
|                | |      + FaceOverlayCanvas         | | ( ) CNN tự thiết kế   |
|                | |                                  | | (•) ResNet-50         |
|                | +----------------------------------+ | Tùy chọn nâng cao:    |
| [Minh họa]     | Số khuôn mặt: 1 | FPS: 23.4 | [●]  | CLAHE/Gamma/TTA/Ngưỡng|
+----------------+--------------------------------------+-----------------------+
```

**Mobile 390 px (1 cột, thanh điều hướng gọn phía trên):**
```text
+-----------------------------------+
| FER Lab            [Minh họa]     |
| [Demo] [Kết quả] [Phương pháp]    |
+-----------------------------------+
| Nhận diện biểu cảm khuôn mặt      |
| [● Trạng thái dịch vụ]            |
| [Webcam] [Video] [Bật camera]     |
| +-------------------------------+ |
| |   Khung xem trước 16:9        | |
| +-------------------------------+ |
| Số mặt: — | FPS: — | [Trạng thái] |
| +-------------------------------+ |
| | Kết quả dự đoán (7 thanh)     | |
| +-------------------------------+ |
| | Cấu hình mô hình & Tùy chọn   | |
| +-------------------------------+ |
+-----------------------------------+
```

**Các biến thể trạng thái đã triển khai trên Demo trực tiếp:**
1. `camera_off`: Icon camera + `"Bật camera để bắt đầu"`.
2. `requesting_permission`: `"Đang xin quyền truy cập camera..."`.
3. `permission_denied`: Cảnh báo đỏ + hướng dẫn cấp quyền lại.
4. `camera_not_found`: Cảnh báo đỏ không tìm thấy thiết bị camera.
5. `loading_model`: Trạng thái đang kiểm tra/nạp checkpoint.
6. `detecting`: Khung bao + nhãn tiếng Việt + 7 điểm softmax.
7. `no_face_detected`: Xóa kết quả cũ, hiển thị `"Không phát hiện khuôn mặt"`.
8. `uncertain`: Điểm cao nhất < ngưỡng → nhãn vàng hổ phách **`Chưa chắc`** nhưng giữ đủ 7 thanh điểm.
9. `video_unreadable`: Thông báo lỗi đọc tệp video.
10. `missing_checkpoint`: Cảnh báo thiếu tệp `.pth`.
11. `service_disconnected`: Cho phép xem trước webcam/video cục bộ và báo `"Chưa kết nối mô hình"`.

### 2.2. Màn hình Kết quả thực nghiệm (`/ket-qua`)

- Hàng bộ lọc: `Tập dữ liệu` (Test / Validation), `Lần chạy A`, `Lần chạy B` (có thể để trống), `Điều kiện ánh sáng` (`clean`, `dark`, `bright`, `shadow` với chú thích *Ánh sáng mô phỏng*), nút nạp tệp `metrics.json` / thư mục `reports`.
- Trạng thái chưa có báo cáo: hộp trống hướng dẫn chạy `src.evaluate`, `npm run sync-reports`, hoặc bật `Chế độ dữ liệu minh họa`.
- Khi có dữ liệu:
  - 3 thẻ chỉ số chính (`Accuracy`, `Macro-F1`, `Số ảnh đánh giá`) kèm tên lần chạy và điều kiện.
  - Kiểm tra cơ sở đối chiếu (`evaluateComparisonBasis`): nếu không đủ điều kiện đối chiếu (khác split, khác nguồn gốc khởi tạo, trộn `sampled_smoke_test = true`, hoặc thử TTA khác SHA-256), hiện cảnh báo **`Chưa đủ thông tin để đối chiếu trực tiếp`**.
  - 2 biểu đồ cột theo 4 điều kiện ánh sáng (A: `#2DD4BF`, B: `#38BDF8`).
  - Ma trận nhầm lẫn 7 × 7 (trục dọc: Nhãn thật, trục ngang: Nhãn dự đoán, chuyển đổi Số lượng / Tỷ lệ theo hàng, hover/click xem ô).
  - Bảng `Kết quả theo lớp` + khối thông tin lần chạy (kiến trúc, khởi tạo, split, CLAHE, Gamma, TTA, SHA-256, nhãn `Kiểm thử nhanh`, khu vực mở rộng `history_snapshot.json` / `learning_curves.png`).

### 2.3. Màn hình Phương pháp (`/phuong-phap`)

- Sơ đồ Pipeline 5 bước (ngang trên desktop, xếp dọc trên mobile/tablet).
- 3 khối giải thích: `Tiền xử lý ánh sáng`, `Huấn luyện và đánh giá`, `Cách đọc kết quả`.
- Bảng tham số biến đổi ánh sáng mô phỏng khớp `src/evaluate.py`.

---

## 3. Luồng Prototype bảo vệ đồ án

1. Mở trang `/` (có thể bật **Chế độ minh họa** ở góc dưới sidebar hoặc dùng `?demo=1`).
2. Bật webcam (`Bật camera`) hoặc chọn video (`Video có sẵn` → `Chọn tệp video`), hoặc chọn các cảnh minh họa (`Nhận diện rõ`, `Ánh sáng yếu (Chưa chắc)`, `Nhiều khuôn mặt`, `Từ chối quyền`...).
3. Quan sát nhãn dẫn đầu, tooltip `Điểm mô hình`, đổi mô hình `CNN tự thiết kế` / `ResNet-50`.
4. Chuyển sang `/ket-qua` → chọn `Lần chạy A` (`test_resnet50_full`) và `Lần chạy B` (`test_cnn_full`) → đổi `Điều kiện ánh sáng` (`Ảnh gốc` → `Thiếu sáng` → `Quá sáng` → `Bóng đổ`) → xem ma trận nhầm lẫn 7 × 7 và chuyển chế độ `Tỷ lệ theo hàng (%)`.
5. Chuyển sang `/phuong-phap` để trình bày sơ đồ quy trình và cách đọc kết quả.
