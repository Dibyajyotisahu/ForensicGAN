import numpy as np, cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def psnr(ref, img):
    """None when no genuine reference is supplied."""
    if ref is None: return None
    return float(peak_signal_noise_ratio(ref, img, data_range=255))

def ssim(ref, img):
    if ref is None: return None
    return float(structural_similarity(ref, img, data_range=255))

def minutiae_prf(detected, truth, tol=10):
    """Greedy one-to-one matching within `tol` px. Returns None if no ground truth."""
    if truth is None: return None
    D = [(p["x"], p["y"]) for p in detected]; T = [(p["x"], p["y"]) for p in truth]; used, tp = set(), 0
    for dx, dy in D:
        best, bj = tol+1e-9, None
        for j, (tx, ty) in enumerate(T):
            d = np.hypot(dx-tx, dy-ty)
            if j not in used and d <= best: best, bj = d, j
        if bj is not None: used.add(bj); tp += 1
    p = tp/len(D) if D else 0.0; r = tp/len(T) if T else 0.0
    return {"precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0, "tp": tp}

def quality_indicators(gray):
    from .minutiae import foreground_mask
    return {"contrast": float(gray.std()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "foreground_coverage": float(foreground_mask(gray, border=0).mean())}
