# FER Lab — Frontend

Giao diện web tiếng Việt cho đồ án **Nhận diện biểu cảm khuôn mặt trong điều kiện ánh sáng phức tạp**.

## 1. Lệnh chạy cục bộ

```powershell
cd frontend
npm install
npm run dev
```

- Giao diện mặc định (ưu tiên dữ liệu thật): `http://localhost:5173/`
- Giao diện bật sẵn chế độ minh họa để trình chiếu: `http://localhost:5173/?demo=1`
- Kiểm tra test & build production:
  ```powershell
  npm test
  npm run build
  ```

## 2. Nạp báo cáo thực nghiệm thật từ `reports/`

Sau khi chạy `src.evaluate` để tạo thư mục `reports/<ten_lan_chay>/` ở gốc repo:

```powershell
cd frontend
npm run sync-reports
```

Lệnh này sao chép `metrics.json`, `per_class.csv`, `history_snapshot.json` và `learning_curves.png` vào `frontend/public/reports/` và tạo `manifest.json`. Ngoài ra, bạn có thể nạp trực tiếp tệp từ trình duyệt tại trang `/ket-qua`.

## 3. Kết nối API suy luận Python (tùy chọn)

1. Tạo `frontend/.env` từ `.env.example`:
   ```env
   VITE_API_BASE_URL=http://127.0.0.1:8000
   ```
2. Ở thư mục gốc repo (trong `venv` Python 3.11 đã cài `requirements.txt` và có file `.pth` trong `weights/`), chạy:
   ```powershell
   .\venv\Scripts\python.exe -m src.api_server --host 127.0.0.1 --port 8000
   ```
