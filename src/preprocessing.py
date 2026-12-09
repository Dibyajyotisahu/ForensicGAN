import numpy as np, cv2
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def read_gray_bytes(data: bytes, filename: str = "") -> np.ndarray:
    """Decode uploaded bytes to a grayscale uint8 array. Raises ValueError for bad input."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if filename and ext not in ALLOWED:
        raise ValueError(f"Unsupported format '{ext}'. Use: {', '.join(sorted(ALLOWED))}")
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError("File could not be decoded as an image.")
    if min(arr.shape) < 32:
        raise ValueError("Image too small (minimum 32 px per side).")
    return arr

def letterbox(gray: np.ndarray, size: int = 256) -> np.ndarray:
    """Aspect-preserving resize onto a square canvas (padded with the border median)."""
    h, w = gray.shape
    s = size / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    r = cv2.resize(gray, (max(1, round(w*s)), max(1, round(h*s))), interpolation=interp)
    pad = int(np.median(np.concatenate([r[0], r[-1], r[:, 0], r[:, -1]])))
    canvas = np.full((size, size), pad, np.uint8)
    y0, x0 = (size-r.shape[0])//2, (size-r.shape[1])//2
    canvas[y0:y0+r.shape[0], x0:x0+r.shape[1]] = r
    return canvas
