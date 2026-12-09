"""Evaluate on the held-out test identities (real clean image = genuine reference)."""
import argparse, numpy as np, pandas as pd, cv2
import config
from src.dataset import find_images, split_by_identity, FingerprintDataset
from src.enhancement import load_generator, enhance_fingerprint, traditional_enhance
from src.evaluation import psnr, ssim
from src.minutiae import detect_minutiae, count_minutiae
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--n", type=int, default=50); a = ap.parse_args()
G, meta = load_generator()
if G is None: raise SystemExit(meta)
_, _, test = split_by_identity(find_images(a.data)); ds = FingerprintDataset(test[:a.n], seed=3, deterministic=True); rows = []
for i in range(len(ds)):
    x, y = ds[i]; deg = ((x[0].numpy()+1)*127.5).astype(np.uint8); ref = ((y[0].numpy()+1)*127.5).astype(np.uint8)
    for name, img in [("Degraded", deg), ("Traditional", traditional_enhance(deg)), ("GAN", enhance_fingerprint(deg, G)[0])]:
        rows.append({"method": name, "psnr": psnr(ref, img), "ssim": ssim(ref, img), **count_minutiae(detect_minutiae(img))})
df = pd.DataFrame(rows).groupby("method").mean(); print(df.round(3)); df.to_csv(config.OUT/"plots"/"test_metrics.csv")
