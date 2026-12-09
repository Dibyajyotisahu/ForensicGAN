"""Dataset loading, identity-aware splitting and synthetic degradation."""
from pathlib import Path
import numpy as np, cv2, torch
from torch.utils.data import Dataset
from .utils import make_synthetic_fingerprint

EXT = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

def find_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in EXT)

def identity_of(path):
    """SOCOFing names look like '1__M_Left_index_finger.BMP' -> subject '1'."""
    n = Path(path).stem
    return n.split("__")[0] if "__" in n else n

def split_by_identity(paths, val=0.1, test=0.1, seed=42):
    ids = sorted({identity_of(p) for p in paths})
    rng = np.random.default_rng(seed); rng.shuffle(ids)
    nv, nt = max(1, int(len(ids)*val)), max(1, int(len(ids)*test))
    test_ids, val_ids = set(ids[:nt]), set(ids[nt:nt+nv])
    pick = lambda s: [p for p in paths if identity_of(p) in s]
    train_ids = set(ids) - test_ids - val_ids
    return pick(train_ids), pick(val_ids), pick(test_ids)

def degrade(img, rng):
    """Gaussian blur, motion blur, brightness, contrast loss, Gaussian & salt-pepper noise,
    occlusion, smudge/distortion."""
    h, w = img.shape
    x = img.astype(np.float32)
    k = int(rng.choice([3, 5, 7])); x = cv2.GaussianBlur(x, (k, k), 0)
    if rng.random() < 0.4:
        L = int(rng.choice([5, 9, 13])); ker = np.zeros((L, L), np.float32); ker[L//2, :] = 1/L
        M = cv2.getRotationMatrix2D((L/2-.5, L/2-.5), rng.uniform(0, 180), 1)
        x = cv2.filter2D(x, -1, cv2.warpAffine(ker, M, (L, L)) / max(1e-6, cv2.warpAffine(ker, M, (L, L)).sum()))
    x = x*rng.uniform(0.6, 1.1) + rng.uniform(-30, 30)
    m = x.mean(); x = (x-m)*rng.uniform(0.4, 0.9) + m
    x += rng.normal(0, rng.uniform(4, 22), x.shape)
    if rng.random() < 0.5:
        r = rng.random(x.shape); p = rng.uniform(0.005, 0.03)
        x[r < p/2] = 0; x[r > 1-p/2] = 255
    if rng.random() < 0.5:
        bh, bw = int(h*rng.uniform(.1, .3)), int(w*rng.uniform(.1, .3))
        y0, x0 = rng.integers(0, h-bh), rng.integers(0, w-bw); x[y0:y0+bh, x0:x0+bw] = x.mean()
    if rng.random() < 0.5:
        amp = rng.uniform(3, 8)
        dx, dy = [cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 20) for _ in "ab"]
        dx, dy = dx/(dx.std()+1e-6)*amp, dy/(dy.std()+1e-6)*amp
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x = cv2.remap(x, gx+dx, gy+dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.8, 2.0))
    return np.clip(x, 0, 255).astype(np.uint8)

class FingerprintDataset(Dataset):
    """Yields (degraded, clean) tensors in [-1,1]. Use `paths` for real data or
    `n_synthetic` for the procedurally-generated demo set."""
    def __init__(self, paths=None, n_synthetic=0, size=256, seed=0, deterministic=False):
        self.paths, self.n, self.size, self.seed, self.det = list(paths or []), n_synthetic, size, seed, deterministic
    def __len__(self): return len(self.paths) or self.n
    def __getitem__(self, i):
        if self.paths:
            g = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)
            if g is None: raise IOError(f"Cannot read {self.paths[i]}")
            g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_AREA)
        else:
            g = make_synthetic_fingerprint(self.seed*100003 + i, self.size)
        rng = np.random.default_rng(self.seed*7919 + i if self.det else None)
        t = lambda a: torch.from_numpy(a.astype(np.float32)/127.5 - 1)[None]
        return t(degrade(g, rng)), t(g)
