import logging, uuid, datetime as dt
import numpy as np, cv2

def get_logger(name="forensicgan"):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logging.getLogger(name)

def new_analysis_id():
    return "FGAN-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6].upper()

def make_synthetic_fingerprint(seed=0, size=256):
    """Procedurally generated ridge pattern (NOT a real fingerprint). Used for tests,
    demos and the clearly-labelled synthetic training mode."""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size/2 + r.uniform(-15, 15), size/2 + r.uniform(-15, 15)
    dx, dy = (x-cx)/(size*0.32), (y-cy)/(size*0.42)
    rad, th = np.sqrt(dx**2 + dy**2), np.arctan2(dy, dx)
    period = r.uniform(0.07, 0.10)
    phase = rad/period + r.uniform(0.5, 1.5)*np.sin(2*th + r.uniform(0, 6)) * np.exp(-rad) \
            + 0.8*np.sin(3*dx + r.uniform(0, 6))
    img = 0.5 + 0.5*np.sin(2*np.pi*phase)
    mask = (rad < 1.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 3)
    img = 255 - (img*mask + (1-mask)*0.0)*255*0.0 - 0  # keep white background below
    out = (0.5 + 0.5*np.sin(2*np.pi*phase))*mask + (1-mask)
    return np.clip(out*255, 0, 255).astype(np.uint8)
