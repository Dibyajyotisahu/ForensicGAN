"""Verify/organise SOCOFing under data/raw/ and write split lists. Download manually (Kaggle licence):
  kaggle datasets download -d ruizgara/socofing -p data/raw --unzip   (or download in browser)"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import find_images, split_by_identity
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
paths = [p for p in find_images(root) if "Altered" not in str(p)] or find_images(root)
if not paths: raise SystemExit(f"No images under {root}. Download SOCOFing first (see README).")
tr, va, te = split_by_identity(paths); Path("data/processed").mkdir(parents=True, exist_ok=True)
json.dump({k: [str(p) for p in v] for k, v in zip(["train", "val", "test"], [tr, va, te])}, open("data/processed/splits.json", "w"), indent=1)
print(f"{len(paths)} images -> train {len(tr)} / val {len(va)} / test {len(te)} (split by subject identity)")
