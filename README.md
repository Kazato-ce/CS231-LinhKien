# Đồ án CS231 – Phân loại 6 loại linh kiện điện tử cơ bản

Đồ án môn **CS231 – Nhập môn Thị giác máy tính**: phân loại 6 loại linh kiện điện tử cơ bản bằng **Bài 1 (KNN + đặc trưng màu)** và **Bài 3 (CNN kiểu LeNet-5)**, kèm ứng dụng web Flask demo local.

## Cấu trúc thư mục
```text
Đồ án/
├── Data/
│   ├── train/{capacitor,diode,inductor,led,resistor,transistor}/
│   └── test/{capacitor,diode,inductor,led,resistor,transistor}/
├── CS231_LinhKien.ipynb    # Notebook Colab (Bài 1 + Bài 3 + export)
└── webapp/
    ├── app.py              # Flask server (KNN + CNN LeNet-5)
    ├── features.py         # Khớp 100% với notebook Colab
    ├── check_parity.py     # Kiểm tra khớp kết quả KNN Colab ↔ local
    ├── requirements.txt
    ├── models/             # Đặt knn.joblib, cnn.keras, meta.json tại đây
    └── templates/index.html
```

## Quy trình chạy
1. Đưa ảnh 6 lớp vào `Data/train/*` và `Data/test/*`, sau đó tải lên Google Drive tại `MyDrive/CS231_LinhKien/data`.
2. Mở [CS231_LinhKien.ipynb](CS231_LinhKien.ipynb) trên Google Colab, điền thông tin sinh viên ở Ô 0 và chạy **Runtime → Run all**.
3. Tải `export_linhkien.zip` về và giải nén đè vào `webapp/`.
4. Tạo môi trường ảo (Python 3.10–3.12), ghim đúng phiên bản từ `models/meta.json["versions"]` vào `webapp/requirements.txt`, cài đặt và chạy:
   ```bash
   cd webapp
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python check_parity.py
   python app.py
   ```
   Mở trình duyệt tại `http://127.0.0.1:5000`.
