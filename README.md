# ForensicGAN – GAN-Based Latent Fingerprint Enhancement (research prototype)
**Not a certified forensic system.** It never establishes identity; GAN output may contain generated detail; minutiae are *candidates*; human examiner verification is required.

## Windows setup
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
## Dataset (SOCOFing, Kaggle – accept licence, download manually)
Unzip so images are under `data/raw/` (e.g. `data/raw/SOCOFing/Real/*.BMP`), then:
`python scripts/prepare_dataset.py data/raw` (writes identity-disjoint train/val/test splits).
## Train / evaluate / run
```
python train.py --data data/raw/SOCOFing/Real --epochs 20      # real training (GPU recommended)
python train.py --synthetic 400 --epochs 5                     # DEMO ONLY: procedural ridge patterns, checkpoint is labelled "synthetic"
python train.py --resume --data data/raw/SOCOFing/Real --epochs 40
python evaluate.py --data data/raw/SOCOFing/Real               # PSNR/SSIM vs genuine clean test images
streamlit run app.py
pytest -q
```
Without a checkpoint the dashboard runs in traditional-only mode (GAN panel disabled, never faked).
Metrics: PSNR/SSIM need a genuine reference (else N/A); precision/recall/F1 need a ground-truth minutiae CSV (`x,y,type`).
Config (size, width, loss weights, LR) lives in `config.py` / CLI flags. NBIS is not bundled; the OpenCV/scikit-image crossing-number detector is used.
