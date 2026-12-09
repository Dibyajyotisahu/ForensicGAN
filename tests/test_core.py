import sys, numpy as np, torch, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from models.generator import UNetGenerator
from models.discriminator import PatchDiscriminator
from src.utils import make_synthetic_fingerprint as syn
from src import preprocessing as pp, enhancement as en, minutiae as mn, evaluation as ev, reporting as rp
from src.dataset import degrade, FingerprintDataset, split_by_identity
import pytest

def test_upload_validation():
    ok, buf = cv2.imencode(".png", syn()); assert pp.read_gray_bytes(buf.tobytes(), "a.png").shape == (256, 256)
    with pytest.raises(ValueError): pp.read_gray_bytes(b"junk", "a.png")
    with pytest.raises(ValueError): pp.read_gray_bytes(buf.tobytes(), "a.exe")

def test_preprocess_and_shapes():
    t, g = en.preprocess_fingerprint(np.zeros((100, 300), np.uint8)); assert t.shape == (1, 1, 256, 256) and g.shape == (256, 256)
    G, D = UNetGenerator(8), PatchDiscriminator(8); x = torch.randn(2, 1, 256, 256)
    assert G(x).shape == x.shape and D(x, x).ndim == 4

def test_checkpoint_roundtrip_and_enhance(tmp_path):
    G = UNetGenerator(8); p = tmp_path / "g.pth"; torch.save({"model": G.state_dict(), "meta": {"base_ch": 8}}, p)
    m, meta = en.load_generator(p, "cpu"); assert m is not None
    out, _ = en.enhance_fingerprint(syn(), m, "cpu"); assert out.shape == (256, 256) and out.dtype == np.uint8
    assert en.load_generator(tmp_path / "none.pth")[0] is None

def test_degradation_and_split():
    g = syn(); d = degrade(g, np.random.default_rng(0)); assert d.shape == g.shape and not np.array_equal(d, g)
    x, y = FingerprintDataset(n_synthetic=2)[0]; assert x.shape == (1, 256, 256) and -1 <= x.min() and x.max() <= 1
    paths = [f"{i}__M_Left_{j}.BMP" for i in range(20) for j in range(3)]
    tr, va, te = split_by_identity(paths); ids = lambda L: {p.split("__")[0] for p in L}
    assert not (ids(tr) & ids(te)) and not (ids(tr) & ids(va))

def test_minutiae_known_skeleton():
    sk = np.zeros((20, 20), np.uint8); sk[10, 2:18] = 1; cn = mn.crossing_number(sk)
    assert cn[10, 2] == 1 and cn[10, 17] == 1 and cn[10, 8] == 2
    sk[3:10, 10] = 1; assert mn.crossing_number(sk)[10, 10] == 3
    m = mn.detect_minutiae(en.traditional_enhance(syn())); c = mn.count_minutiae(m); assert c["total"] == len(m)
    assert mn.draw_minutiae(syn(), m).shape == (256, 256, 3)

def test_evaluation():
    a = syn(); assert ev.psnr(None, a) is None and ev.ssim(None, a) is None and ev.minutiae_prf([], None) is None
    assert ev.ssim(a, a) == pytest.approx(1.0) and ev.psnr(a, a) > 90
    d = [{"x": 10, "y": 10, "type": "ending"}, {"x": 100, "y": 100, "type": "ending"}]; t = [{"x": 12, "y": 11, "type": "ending"}]
    r = ev.minutiae_prf(d, t, tol=5); assert r["precision"] == 0.5 and r["recall"] == 1.0

def test_pdf():
    pdf = rp.build_report({"Analysis ID": "X"}, {"A": syn()}, [["a", "b"], [1, 2]], ["note"]); assert pdf[:4] == b"%PDF"
