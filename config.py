"""Central configuration for ForensicGAN."""
from pathlib import Path
import torch

ROOT = Path(__file__).parent
IMG_SIZE = 256          # must be divisible by 32
BASE_CH = 32            # generator/discriminator width (raise to 64 for a bigger model)
LAMBDA_L1 = 100.0       # reconstruction weight
LAMBDA_ADV = 1.0        # adversarial weight
LR = 2e-4
BATCH = 8
EPOCHS = 20
CKPT_DIR = ROOT / "models" / "checkpoints"
GEN_PATH = ROOT / "models" / "generator.pth"
DISC_PATH = ROOT / "models" / "discriminator.pth"
OUT = ROOT / "outputs"
HISTORY_CSV = OUT / "history.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
