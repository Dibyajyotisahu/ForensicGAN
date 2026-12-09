"""Write degraded copies of clean images for inspection: python scripts/generate_degraded_data.py <clean_dir> <out_dir>"""
import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import find_images, degrade
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
for p in find_images(src)[:200]:
    g = cv2.resize(cv2.imread(str(p), 0), (256, 256)); cv2.imwrite(str(out/f"{p.stem}.png"), degrade(g, rng))
