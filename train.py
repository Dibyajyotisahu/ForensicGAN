"""Train the conditional GAN. Real data: --data data/raw/SOCOFing. Pipeline demo: --synthetic N."""
import argparse, csv, torch, torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config
from models.generator import UNetGenerator
from models.discriminator import PatchDiscriminator
from src.dataset import FingerprintDataset, find_images, split_by_identity
from src.utils import get_logger
log = get_logger("train")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS); ap.add_argument("--batch", type=int, default=config.BATCH)
    ap.add_argument("--size", type=int, default=config.IMG_SIZE); ap.add_argument("--ch", type=int, default=config.BASE_CH)
    ap.add_argument("--lr", type=float, default=config.LR); ap.add_argument("--lam", type=float, default=config.LAMBDA_L1)
    ap.add_argument("--resume", action="store_true"); a = ap.parse_args()
    if a.synthetic:
        tr = FingerprintDataset(n_synthetic=a.synthetic, size=a.size, seed=1)
        va = FingerprintDataset(n_synthetic=max(8, a.synthetic//10), size=a.size, seed=2, deterministic=True); src = "synthetic (DEMO ONLY)"
    elif a.data:
        paths = find_images(a.data)
        if not paths: raise SystemExit(f"No images found in {a.data}. See README for dataset download.")
        ptr, pva, _ = split_by_identity(paths)
        tr, va = FingerprintDataset(ptr, size=a.size), FingerprintDataset(pva, size=a.size, seed=2, deterministic=True); src = "SOCOFing/user data"
    else: raise SystemExit("Provide --data <folder> or --synthetic N")
    dev = config.DEVICE; log.info("device=%s train=%d val=%d source=%s", dev, len(tr), len(va), src)
    dl, vdl = DataLoader(tr, a.batch, shuffle=True, num_workers=0, drop_last=True), DataLoader(va, a.batch)
    G, D = UNetGenerator(a.ch).to(dev), PatchDiscriminator(a.ch).to(dev)
    oG = torch.optim.Adam(G.parameters(), a.lr, betas=(.5, .999)); oD = torch.optim.Adam(D.parameters(), a.lr, betas=(.5, .999))
    bce, l1 = nn.BCEWithLogitsLoss(), nn.L1Loss(); hist, ep0 = [], 0
    last = config.CKPT_DIR / "last.pth"; config.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if a.resume and last.exists():
        c = torch.load(last, map_location=dev); G.load_state_dict(c["G"]); D.load_state_dict(c["D"])
        oG.load_state_dict(c["oG"]); oD.load_state_dict(c["oD"]); ep0, hist = c["epoch"], c["hist"]; log.info("resumed at epoch %d", ep0)
    for ep in range(ep0, a.epochs):
        G.train(); D.train(); gs = ds = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev); f = G(x)
            pr, pf = D(x, y), D(x, f.detach())
            lD = .5*(bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf))); oD.zero_grad(); lD.backward(); oD.step()
            pg = D(x, f); lG = config.LAMBDA_ADV*bce(pg, torch.ones_like(pg)) + a.lam*l1(f, y); oG.zero_grad(); lG.backward(); oG.step()
            gs += lG.item(); ds += lD.item()
        G.eval(); v = 0
        with torch.no_grad():
            for x, y in vdl: v += l1(G(x.to(dev)), y.to(dev)).item()*len(x)
        row = dict(epoch=ep+1, g_loss=gs/len(dl), d_loss=ds/len(dl), val_l1=v/len(va)); hist.append(row); log.info(row)
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(), "epoch": ep+1, "hist": hist}, last)
        meta = {"trained_on": src, "epochs": ep+1, "base_ch": a.ch, "size": a.size, "val_l1": row["val_l1"]}
        torch.save({"model": G.state_dict(), "meta": meta}, config.GEN_PATH); torch.save({"model": D.state_dict(), "meta": meta}, config.DISC_PATH)
    (config.OUT/"plots").mkdir(parents=True, exist_ok=True)
    with open(config.OUT/"plots"/"losses.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, hist[0].keys()); w.writeheader(); w.writerows(hist)
    x, y = next(iter(vdl)); G.eval()
    with torch.no_grad(): f = G(x.to(dev)).cpu()
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    for i, (im, t) in enumerate([(y[0], "Clean target"), (x[0], "Degraded input"), (f[0], "Generated")]):
        ax[0, i].imshow(im[0], cmap="gray"); ax[0, i].set_title(t); ax[0, i].axis("off")
    ax[0, 3].axis("off"); ax[1, 0].plot([h["g_loss"] for h in hist]); ax[1, 0].set_title("Generator loss")
    ax[1, 1].plot([h["d_loss"] for h in hist]); ax[1, 1].set_title("Discriminator loss")
    ax[1, 2].plot([h["val_l1"] for h in hist]); ax[1, 2].set_title("Validation L1"); ax[1, 3].axis("off")
    fig.savefig(config.OUT/"plots"/"training_summary.png", dpi=110); log.info("saved %s", config.GEN_PATH)

if __name__ == "__main__": main()
