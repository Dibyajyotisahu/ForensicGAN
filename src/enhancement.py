"""GAN and traditional enhancement."""
import time, numpy as np, cv2, torch
from pathlib import Path
import config
from models.generator import UNetGenerator
from .preprocessing import letterbox

def load_generator(path=config.GEN_PATH, device=config.DEVICE):
    """Return (model, meta). If checkpoint missing/invalid -> (None, reason string)."""
    p = Path(path)
    if not p.exists():
        return None, f"No checkpoint at {p}. Run train.py first (or use traditional enhancement)."
    try:
        ck = torch.load(p, map_location=device)
        meta = ck.get("meta", {}); G = UNetGenerator(meta.get("base_ch", config.BASE_CH)).to(device)
        G.load_state_dict(ck["model"]); G.eval()
        return G, meta
    except Exception as e:
        return None, f"Checkpoint could not be loaded: {e}"

def preprocess_fingerprint(gray, size=config.IMG_SIZE):
    g = letterbox(gray, size)
    return torch.from_numpy(g.astype(np.float32)/127.5 - 1)[None, None], g

def postprocess_fingerprint(t):
    a = t.detach().cpu().squeeze().numpy()
    return np.clip((a+1)*127.5, 0, 255).astype(np.uint8)

@torch.no_grad()
def enhance_fingerprint(gray, G, device=config.DEVICE, size=config.IMG_SIZE):
    """Returns (enhanced uint8, seconds)."""
    t0 = time.time(); x, _ = preprocess_fingerprint(gray, size)
    out = postprocess_fingerprint(G(x.to(device)))
    return out, time.time()-t0

def save_enhanced_image(img, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img): raise IOError(f"Could not write {path}")
    return path

def ridge_enhance(gray, n=12, ksize=21):
    """Gabor filter bank; max response over orientations."""
    f = 255 - gray.astype(np.float32); resp = []
    for k in range(n):
        ker = cv2.getGaborKernel((ksize, ksize), 4.0, np.pi*k/n, 8.0, 0.6, 0)
        resp.append(cv2.filter2D(f, -1, ker))
    r = np.max(resp, 0); r = (r-r.min())/(np.ptp(r)+1e-6)
    return (255 - r*255).astype(np.uint8)

def traditional_enhance(gray, size=config.IMG_SIZE):
    """Denoise -> CLAHE -> Gabor ridge enhancement (traditional baseline)."""
    g = letterbox(gray, size)
    g = cv2.fastNlMeansDenoising(g, None, 10, 7, 21)
    g = cv2.createCLAHE(2.5, (8, 8)).apply(g)
    return ridge_enhance(g)

def traditional_variants(gray, size=config.IMG_SIZE):
    g = letterbox(gray, size)
    return {"Histogram equalization": cv2.equalizeHist(g),
            "CLAHE": cv2.createCLAHE(2.5, (8, 8)).apply(g),
            "Gaussian denoise": cv2.GaussianBlur(g, (5, 5), 0),
            "Adaptive threshold": cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4),
            "Ridge enhancement": ridge_enhance(g)}
