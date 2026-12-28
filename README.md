# Đồ án CS231 – Phân loại 6 loại linh kiện điện tử cơ bản

Đồ án môn **CS231 – Nhập môn Thị giác máy tính**: phân loại 6 loại linh kiện điện tử cơ bản bằng **Bài 1 (KNN + đặc trưng màu)** và **Bài 3 (CNN kiểu LeNet-5)**, kèm ứng dụng web Flask demo.

## Cấu trúc thư mục
```text
Đồ án/
├── Data/
│   ├── train/{capacitor,diode,inductor,led,resistor,transistor}/
│   └── test/{capacitor,diode,inductor,led,resistor,transistor}/
├── CS231_LinhKien.ipynb    # Notebook Colab (Bài 1 + Bài 3 + export)
├── render.yaml             # Cấu hình deploy nhanh (Docker)
└── webapp/
    ├── app.py              # Flask server (KNN + CNN LeNet-5)
    ├── Dockerfile          # Chạy online trên Hugging Face Spaces / Render
    ├── features.py         # Khớp 100% với notebook Colab
    ├── check_parity.py     # Kiểm tra khớp kết quả KNN Colab ↔ local
    ├── requirements.txt
    ├── models/             # knn.joblib, cnn.keras, meta.json
    └── templates/index.html
```

## 1. Chạy local
```bash
cd webapp
python app.py
```
Mở trình duyệt tại `http://127.0.0.1:5000`.

## 2. Đưa web lên chạy online miễn phí 24/7 (Hugging Face Spaces — Docker, 16 GB RAM miễn phí)
1. Tạo tài khoản tại https://huggingface.co/ → chọn **New Space** → SDK: **Docker (Blank)** → Public.
2. Upload toàn bộ nội dung thư mục `webapp/` lên Space (gồm `app.py`, `features.py`, `Dockerfile`, `requirements.txt`, `models/`, `templates/`).
3. Chờ vài phút Space build xong là có link `https://<username>-<space>.hf.space` chạy 24/7 trên cả điện thoại và máy tính.

## 3. Mở link online tạm thời ngay từ máy cá nhân (Cloudflare Quick Tunnel)
```bash
cd webapp
python app.py
# Ở cửa sổ terminal khác:
cloudflared tunnel --url http://127.0.0.1:5000
```
Lấy đường dẫn `https://....trycloudflare.com` để mở từ bất kỳ thiết bị nào (hoạt động khi máy tính đang bật).
