import json
import os
from pathlib import Path
import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix
import features as F

BASE = Path(__file__).parent
MODELS = BASE / "models"
META_PATH = MODELS / "meta.json"

if not META_PATH.exists():
    raise FileNotFoundError(
        f"Không tìm thấy '{META_PATH}'. Hãy chạy CS231_LinhKien.ipynb trên Colab, "
        "tải export_linhkien.zip và giải nén vào thư mục webapp/."
    )

meta = json.loads(META_PATH.read_text(encoding="utf-8"))
CLASS_NAMES = meta["class_names"]
VN = {
    "capacitor": "Tụ điện",
    "diode": "Diode",
    "inductor": "Cuộn cảm",
    "led": "LED",
    "resistor": "Điện trở",
    "transistor": "Transistor (BJT)",
}

SK = {"KNN": ("knn", joblib.load(MODELS / "knn.joblib"))}
try:
    import tensorflow as tf
    CNN = tf.keras.models.load_model(MODELS / "cnn.keras")
except Exception as e:  # web vẫn chạy được phần KNN
    print("Không nạp được CNN:", e)
    CNN = None

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


def top3(probs):
    idx = np.argsort(-probs)[:3]
    return [
        {"label": VN.get(CLASS_NAMES[i], CLASS_NAMES[i]), "prob": float(probs[i])}
        for i in idx
    ]


@app.errorhandler(413)
def too_large(_err):
    return jsonify(error="File ảnh vượt quá giới hạn 10 MB"), 413


@app.get("/health")
def health():
    return jsonify(status="ok", models={"knn": True, "cnn": CNN is not None})


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(error="Chưa chọn ảnh"), 400
    try:
        raw = f.read()
        rgb = F.load_image_rgb(raw)
        rgb_cnn = F.load_image_rgb(raw, interp=cv2.INTER_LINEAR)  # gần với cách Keras thu nhỏ ảnh khi huấn luyện
    except Exception:
        return jsonify(error="Không đọc được file ảnh"), 400

    out = []
    for title, (key, model) in SK.items():
        feat = meta["feature"][key]
        x = F.extract(rgb, feat).reshape(1, -1)
        pred = int(model.predict(x)[0])
        item = {
            "method": title,
            "feature": feat,
            "label": VN.get(CLASS_NAMES[pred], CLASS_NAMES[pred]),
        }
        if hasattr(model, "predict_proba"):
            item["top3"] = top3(model.predict_proba(x)[0])
        out.append(item)
    if CNN is not None:
        p = CNN.predict(rgb_cnn[None].astype("float32"), verbose=0)[0]
        pred_c = int(p.argmax())
        out.append({
            "method": "CNN (LeNet-5)",
            "feature": "pixel 128x128x3",
            "label": VN.get(CLASS_NAMES[pred_c], CLASS_NAMES[pred_c]),
            "top3": top3(p),
        })
    return jsonify(results=out)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.run(host=host, port=port, debug=False)
