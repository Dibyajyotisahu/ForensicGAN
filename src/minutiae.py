"""Crossing-number minutiae detection (OpenCV + scikit-image fallback; NBIS not required)."""
import numpy as np, cv2
from skimage.morphology import skeletonize

_OFF = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]  # circular neighbourhood

def foreground_mask(gray, block=16, thr=8.0, border=10):
    f = gray.astype(np.float32); k = (block, block)
    var = cv2.blur(f*f, k) - cv2.blur(f, k)**2
    m = (np.sqrt(np.maximum(var, 0)) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((block, block), np.uint8))
    return cv2.erode(m, np.ones((2*border+1, 2*border+1), np.uint8))

def skeleton_of(gray):
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return skeletonize(bw > 0).astype(np.uint8)

def crossing_number(sk):
    p = np.pad(sk, 1); h, w = sk.shape
    nb = [p[1+dy:1+dy+h, 1+dx:1+dx+w].astype(np.int16) for dy, dx in _OFF]
    return sum(np.abs(nb[i] - nb[(i+1) % 8]) for i in range(8)) // 2

def detect_minutiae(gray, min_dist=8, border=10):
    """Returns list of dicts {x,y,type} with type 'ending' (CN=1) or 'bifurcation' (CN=3).
    These are CANDIDATE minutiae, not verified forensic features."""
    sk = skeleton_of(gray); cn = crossing_number(sk); mask = foreground_mask(gray, border=border).astype(bool)
    pts = [(x, y, "ending") for y, x in zip(*np.where((sk == 1) & (cn == 1) & mask))]
    pts += [(x, y, "bifurcation") for y, x in zip(*np.where((sk == 1) & (cn == 3) & mask))]
    if not pts: return []
    xy = np.array([(p[0], p[1]) for p in pts], np.float32)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2); np.fill_diagonal(d, 1e9)
    keep = d.min(1) >= min_dist          # drops clustered points / spurs / duplicates
    return [{"x": int(p[0]), "y": int(p[1]), "type": p[2]} for p, k in zip(pts, keep) if k]

def count_minutiae(m):
    e = sum(1 for p in m if p["type"] == "ending")
    return {"endings": e, "bifurcations": len(m)-e, "total": len(m)}

def draw_minutiae(gray, m, r=4):
    """RGB image: red = ridge endings, green = bifurcations."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for p in m:
        cv2.circle(rgb, (p["x"], p["y"]), r, (255, 0, 0) if p["type"] == "ending" else (0, 255, 0), 1)
    return rgb
