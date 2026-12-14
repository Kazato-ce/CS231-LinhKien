"""features.py — trích xuất đặc trưng màu sắc và hình dạng HOG. Dùng CHUNG cho Colab và web app."""
import cv2
import numpy as np
from sklearn.cluster import KMeans

IMG_SIZE = 128  # đồng bộ với đầu vào CNN 128x128x3


def load_image_rgb(src, interp=cv2.INTER_AREA):
    """src: đường dẫn hoặc bytes. Trả về ảnh RGB uint8 kích thước IMG_SIZE x IMG_SIZE."""
    if isinstance(src, (bytes, bytearray)):
        bgr = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    else:
        path_str = str(src)
        bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if bgr is None:
            # Fallback cho đường dẫn có dấu tiếng Việt trên Windows
            try:
                bgr = cv2.imdecode(np.fromfile(path_str, dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                bgr = None
    if bgr is None:
        raise ValueError("Không đọc được ảnh")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # OpenCV đọc BGR -> đổi sang RGB
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=interp)


def hist_rgb_256(rgb):
    """3 histogram RIÊNG (R, G, B), mỗi cái 256 bin, chuẩn hoá tổng=1 -> 768 chiều."""
    parts = []
    for c in range(3):
        h = cv2.calcHist([rgb], [c], None, [256], [0, 256]).flatten()
        parts.append(h / h.sum())
    return np.concatenate(parts)


def hist_hsv(rgb, bins=8):
    """Histogram CHUNG 3 chiều trên HSV với bins x bins x bins ô, chuẩn hoá tổng=1.
    bins=8 -> 512 chiều; bins=16 -> 4096 chiều.
    OpenCV: H in [0,180), S,V in [0,256)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [bins] * 3, [0, 180, 0, 256, 0, 256]).flatten()
    return h / h.sum()


def color_moments(rgb, space="hsv"):
    """Moment màu trên HSV: mỗi kênh lấy (trung bình, độ lệch chuẩn, độ lệch/skewness) -> 9 chiều."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if space == "hsv" else rgb
    px = img.reshape(-1, 3).astype(np.float64)
    mean = px.mean(axis=0)
    std = px.std(axis=0)
    skew = np.cbrt(((px - mean) ** 3).mean(axis=0))      # căn bậc 3 của moment bậc 3
    return np.concatenate([mean, std, skew])


def dominant_colors(rgb, k=3, seed=42):
    """Màu chủ đạo bằng K-means (k=3) trên ảnh thu nhỏ 32x32.
    Đặc trưng = 3 tâm cụm (RGB/255) sắp theo tỉ lệ giảm dần + 3 tỉ lệ -> 12 chiều."""
    small = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA)
    px = small.reshape(-1, 3).astype(np.float64)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(px)
    counts = np.bincount(km.labels_, minlength=k)
    order = np.argsort(-counts)
    centers = km.cluster_centers_[order] / 255.0
    ratios = counts[order] / counts.sum()
    return np.concatenate([centers.flatten(), ratios])


def hog_features(rgb):
    """Đặc trưng hình dạng HOG (Histogram of Oriented Gradients) trên ảnh xám 128x128.
    winSize=(128,128), blockSize=(32,32), blockStride=(16,16), cellSize=(16,16), nbins=9
    -> 7x7 blocks x 4 cells x 9 bins = 1764 chiều (đã chuẩn hoá L2-Hys từng block)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog = cv2.HOGDescriptor(
        _winSize=(IMG_SIZE, IMG_SIZE),
        _blockSize=(32, 32),
        _blockStride=(16, 16),
        _cellSize=(16, 16),
        _nbins=9,
    )
    return hog.compute(gray).flatten().astype(np.float64)


def hsv8_hog_features(rgb):
    """Kết hợp đặc trưng màu HSV 8x8x8 (512 chiều) + đặc trưng hình dạng HOG (1764 chiều) -> 2276 chiều."""
    return np.concatenate([hist_hsv(rgb, 8), hog_features(rgb)])


EXTRACTORS = {
    "rgb256":   hist_rgb_256,
    "hsv8":     lambda im: hist_hsv(im, 8),
    "hsv16":    lambda im: hist_hsv(im, 16),
    "moments":  color_moments,
    "dominant": dominant_colors,
    "hog":      hog_features,
    "hsv8_hog": hsv8_hog_features,
}
NEEDS_SCALER = {"moments", "dominant"}   # đặc trưng khác thang đo -> chuẩn hoá bằng StandardScaler


def extract(rgb, name):
    return EXTRACTORS[name](rgb)
