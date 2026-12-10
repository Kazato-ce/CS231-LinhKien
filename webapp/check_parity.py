import json
import sys
from pathlib import Path
import joblib
import features as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

meta = json.loads(Path("models/meta.json").read_text(encoding="utf-8"))
cn = meta["class_names"]
knn = joblib.load("models/knn.joblib")

ok = True
for s in json.loads(Path("parity_samples.json").read_text(encoding="utf-8")):
    x = F.extract(
        F.load_image_rgb(Path("parity_images") / s["file"]),
        meta["feature"]["knn"],
    ).reshape(1, -1)
    a = cn[int(knn.predict(x)[0])]
    same = a == s["knn"]
    ok &= same
    print(s["file"], "OK" if same else f"LỆCH (local {a} vs colab {s['knn']})")

print("PARITY:", "ĐẠT" if ok else "KHÔNG ĐẠT")
