"""ForensicGAN dashboard: streamlit run app.py"""
import time, cv2, numpy as np, pandas as pd, streamlit as st
import config
from src import preprocessing as pp, enhancement as en, minutiae as mn, evaluation as ev, reporting as rp
from src.utils import new_analysis_id, make_synthetic_fingerprint, get_logger
log = get_logger("app")
st.set_page_config(page_title="ForensicGAN", page_icon="🔍", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html,body,[class*="css"],.stApp{font-family:'Nunito',sans-serif;}
.stApp{background:linear-gradient(180deg,#FBF7F2 0%,#F6EEE4 100%);color:#2B2D42}
section[data-testid=stSidebar]{background:#F1E8DD;border-right:1px solid #E5D8C8}
h1,h2,h3{color:#1F6F78;font-weight:800}
.hero{background:linear-gradient(135deg,#1F6F78,#3A9AA3);color:#fff;border-radius:20px;padding:28px 32px;margin-bottom:14px;box-shadow:0 8px 24px rgba(31,111,120,.25)}
.hero h1{color:#fff;margin:0 0 6px 0}.hero p{margin:0;opacity:.92;font-size:1.05rem}
.card{background:#fff;border:1px solid #EADFD0;border-radius:16px;padding:16px 18px;margin:6px 0;box-shadow:0 2px 10px rgba(43,45,66,.06)}
.note{background:#FFF4E5;border-left:5px solid #E07A5F;border-radius:10px;padding:10px 14px;font-size:.92rem;margin-bottom:10px}
.steps{display:flex;gap:8px;margin:10px 0 18px}
.step{flex:1;text-align:center;padding:8px 4px;border-radius:999px;background:#F1E8DD;color:#8a7f72;font-weight:700;font-size:.9rem}
.step.done{background:#1F6F78;color:#fff}
.stButton>button,.stDownloadButton>button{background:#E07A5F;color:#fff;border:0;border-radius:999px;padding:.55rem 1.4rem;font-weight:700}
.stButton>button:hover,.stDownloadButton>button:hover{background:#c96548;color:#fff}
[data-testid=stMetric]{background:#fff;border:1px solid #EADFD0;border-radius:14px;padding:10px 14px}
</style>""", unsafe_allow_html=True)
S = st.session_state
for k in ("orig", "name", "trad", "gan", "gan_time", "trad_time", "minu", "src", "ref", "truth", "aid"): S.setdefault(k, None)

def stepper():
    done = [S.orig is not None, S.trad is not None, S.minu is not None, bool(S.get("pdf"))]
    labels = ["1 Upload", "2 Enhance", "3 Minutiae", "4 Report"]
    st.markdown('<div class="steps">' + "".join(
        f'<div class="step {"done" if d else ""}">{"✓ " if d else ""}{l}</div>'
        for d, l in zip(done, labels)) + '</div>', unsafe_allow_html=True)
    
@st.cache_resource
def _gen(): return en.load_generator()
G, meta = _gen()
png = lambda a: cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if a.ndim == 3 else a)[1].tobytes()

st.sidebar.title("🔍 FORENSICGAN")
ICONS = {"Home": "🏠 Home", "Upload": "📤 Upload", "Enhancement": "✨ Enhancement",
         "Minutiae": "🔎 Minutiae", "Evaluation": "📊 Evaluation", "Forensic Report": "📄 Forensic Report"}
page = st.sidebar.radio("Navigate", list(ICONS), format_func=lambda p: ICONS[p])
st.sidebar.caption("Device: " + str(config.DEVICE))
st.sidebar.markdown("**Model:** " + (f"loaded ({meta.get('trained_on')}, {meta.get('epochs')} ep)" if G else "not available")) # type: ignore
st.markdown('<div class="hero"><h1>🔍 ForensicGAN</h1><p>Turn blurry, smudged fingerprints into clearer ridge patterns, and see exactly what changed.</p></div>', unsafe_allow_html=True)
stepper()
st.markdown('<div class="note">💡 <b>Please note:</b> this is a research prototype, not a certified forensic tool. Enhanced images can contain generated detail and never prove identity. A trained human examiner must verify every result.</div>', unsafe_allow_html=True)

if page == "Home":
    st.subheader("Overview"); st.write("Upload a low-quality fingerprint → preprocess → enhance (GAN and traditional) → detect candidate minutiae → evaluate → PDF report.")
    c = st.columns(3)
    c[0].markdown(f'<div class="card"><b>Generator checkpoint</b><br>{"Loaded" if G else meta}</div>', unsafe_allow_html=True)
    c[1].markdown(f'<div class="card"><b>Training data</b><br>{meta.get("trained_on", "none") if G else "none"}</div>', unsafe_allow_html=True) # type: ignore
    c[2].markdown(f'<div class="card"><b>Dataset</b><br>{len(list(config.ROOT.glob("data/raw/**/*.BMP")))} raw BMPs found</div>', unsafe_allow_html=True)
    st.code("Upload → Validate → Preprocess → GAN Enhance → Minutiae (CN method) → Metrics → PDF", language=None)
    if G and "synthetic" in str(meta.get("trained_on")): st.warning("The loaded model was trained on SYNTHETIC data (demo only).") # type: ignore
    if not G: st.info("No trained model: GAN column is disabled; traditional enhancement and minutiae detection still work. Train with `python train.py --synthetic 400 --epochs 5` (demo) or on SOCOFing.")
    if st.button("Load synthetic demo image (not a real fingerprint)"):
        S.orig, S.name, S.aid = make_synthetic_fingerprint(7), "synthetic_demo.png", new_analysis_id(); S.trad = S.gan = S.minu = None; st.success("Loaded. Go to Enhancement.")

elif page == "Upload":
    f = st.file_uploader("Fingerprint image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if f:
        try:
            S.orig = pp.read_gray_bytes(f.getvalue(), f.name); S.name, S.aid = f.name, new_analysis_id(); S.trad = S.gan = S.minu = None
        except ValueError as e: st.error(str(e))
    if S.orig is not None:
        st.write(f"**{S.name}** – {S.orig.shape[1]}×{S.orig.shape[0]} px, analysis ID `{S.aid}`")
        st.image(S.orig, caption="Grayscale preview (original is never modified)", width=360)

elif page == "Enhancement":
    if S.orig is None: st.info("Upload an image first.")
    else:
        if st.button("Enhance"):
            with st.spinner("Processing…"):
                t0 = time.time(); S.trad = en.traditional_enhance(S.orig); S.trad_time = time.time()-t0
                S.gan, S.gan_time = en.enhance_fingerprint(S.orig, G) if G else (None, None); S.minu = None
        if S.trad is not None:
            c = st.columns(3); c[0].image(pp.letterbox(S.orig), caption="Original (resized)")
            c[1].image(S.trad, caption=f"Traditional ({S.trad_time:.2f}s)")
            if S.gan is not None: c[2].image(S.gan, caption=f"GAN-enhanced ({S.gan_time:.2f}s)")
            else: c[2].warning("GAN unavailable: " + str(meta))
            d = st.columns(2); d[0].download_button("Download traditional", png(S.trad), "traditional.png", "image/png")
            if S.gan is not None: d[1].download_button("Download GAN-enhanced", png(S.gan), "gan_enhanced.png", "image/png")
            st.subheader("Other traditional techniques")
            variants = en.traditional_variants(S.orig)
            for col, (k, v) in zip(st.columns(len(variants)), variants.items()):
                col.image(v, caption=k, width="stretch")

elif page == "Minutiae":
    if S.trad is None: st.info("Run Enhancement first.")
    else:
        opts = ["Traditional"] + (["GAN"] if S.gan is not None else []); S.src = st.radio("Image to analyse", opts, horizontal=True)
        img = S.gan if S.src == "GAN" else S.trad; md = st.slider("Minimum distance (px)", 4, 16, 8)
        S.minu = mn.detect_minutiae(img, md); n = mn.count_minutiae(S.minu); ann = mn.draw_minutiae(img, S.minu)
        c = st.columns([2, 1]); c[0].image(ann, caption="Red = ridge endings, green = bifurcations (candidates)")
        c[1].metric("Ridge endings", n["endings"]); c[1].metric("Bifurcations", n["bifurcations"]); c[1].metric("Total candidates", n["total"])
        st.download_button("Download annotated image", png(ann), "minutiae.png", "image/png")

elif page == "Evaluation":
    if S.trad is None: st.info("Run Enhancement first.")
    else:
        r = st.file_uploader("Optional genuine clean reference image (enables PSNR/SSIM)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="ref_upload")
        t = st.file_uploader("Optional ground-truth minutiae CSV (columns x,y,type)", type=["csv"], key="truth_upload")
        try:
            S.ref = cv2.resize(pp.read_gray_bytes(r.getvalue(), r.name), (config.IMG_SIZE,)*2) if r else None
            S.truth = pd.read_csv(t).to_dict("records") if t else None
            if S.truth is not None: S.truth = [{"x": int(p["x"]), "y": int(p["y"]), "type": p.get("type", "")} for p in S.truth]
        except Exception as e: st.error(f"Input error: {e}"); S.ref = S.truth = None
        imgs = {"Original": pp.letterbox(S.orig), "Traditional": S.trad, **({"GAN": S.gan} if S.gan is not None else {})}; rows = []
        for k, im in imgs.items():
            m = mn.detect_minutiae(im); n = mn.count_minutiae(m); q = ev.quality_indicators(im); prf = ev.minutiae_prf(m, S.truth)
            ps, ss = ev.psnr(S.ref, im), ev.ssim(S.ref, im); f = lambda v, d=3: "N/A" if v is None else round(v, d)
            rows.append({"Image": k, "PSNR": f(ps, 2), "SSIM": f(ss), "Endings": n["endings"], "Bifurcations": n["bifurcations"], "Total": n["total"],
                         "Precision": f(prf and prf["precision"]), "Recall": f(prf and prf["recall"]), "F1": f(prf and prf["f1"]),
                         "Contrast": round(q["contrast"], 1), "Sharpness": round(q["sharpness"], 1), "Coverage": round(q["foreground_coverage"], 2)})
        df = pd.DataFrame(rows); S.metrics = df; st.dataframe(df, width="stretch", hide_index=True)
        import plotly.graph_objects as go
        LAY = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Nunito, sans-serif", color="#2B2D42"), margin=dict(l=10, r=10, t=55, b=10)) 
        c1, c2 = st.columns(2)
        bar = go.Figure()
        for col, color in [("Endings", "#D62839"), ("Bifurcations", "#2E9E5B")]:
            bar.add_bar(x=df["Image"], y=df[col], name=col, marker=dict(color=color), text=df[col], textposition="outside")
        bar.update_layout(title="Candidate minutiae by image", barmode="group", bargap=0.35, yaxis=dict(gridcolor="#EADFD0"), legend=dict(orientation="h", y=-0.15), **LAY) # type: ignore
        c1.plotly_chart(bar, width="stretch")
        pick = c2.selectbox("Minutiae mix for", df["Image"]); row = df[df["Image"] == pick].iloc[0]
        if row["Total"] > 0:
            donut = go.Figure(go.Pie(labels=["Ridge endings", "Bifurcations"], values=[row["Endings"], row["Bifurcations"]], hole=0.62,
                                    marker=dict(colors=["#D62839", "#2E9E5B"], line=dict(color="#FBF7F2", width=3)), textinfo="percent+label"))
            donut.add_annotation(text=f"<b>{int(row['Total'])}</b><br>candidates", showarrow=False, font=dict(size=18))
            donut.update_layout(title=f"{pick}: endings vs bifurcations", showlegend=False, **LAY); c2.plotly_chart(donut, width="stretch") # type: ignore
        else: c2.info("No candidate minutiae detected in this image.")
        cols = ["Contrast", "Sharpness", "Coverage"]; mx = df[cols].max().replace(0, 1); pal = ["#8a7f72", "#E07A5F", "#1F6F78"]
        radar = go.Figure()
        for i, r in df.iterrows():
            v = [float(r[c] / mx[c]) for c in cols]
            radar.add_trace(go.Scatterpolar(r=v + v[:1], theta=cols + cols[:1], fill="toself", name=r["Image"], line=dict(color=pal[i % 3]), opacity=0.55)) # type: ignore
        radar.update_layout(title="Image-quality indicators (scaled to the highest value among these images)", polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False, gridcolor="#EADFD0")), **LAY) # type: ignore
        st.plotly_chart(radar, width="stretch")

        
        st.caption("N/A = needs a genuine reference / ground truth. Higher minutiae count ≠ better quality; quality indicators ≠ forensic accuracy.")

else:
    if S.trad is None: st.info("Run Enhancement first.")
    else:
        if st.button("GENERATE FORENSIC REPORT"):
            best = S.gan if S.gan is not None else S.trad; m = S.minu if S.minu is not None else mn.detect_minutiae(best); n = mn.count_minutiae(m)
            ps, ss = (ev.psnr(S.ref, best), ev.ssim(S.ref, best)); fmt = lambda v, d: "N/A (no reference)" if v is None else f"{v:.{d}f}"
            info = {"Analysis ID": S.aid, "Date/time": time.strftime("%Y-%m-%d %H:%M:%S"), "Input file": S.name,
                    "Dimensions": f"{S.orig.shape[1]}x{S.orig.shape[0]}", "Ridge endings": n["endings"], "Bifurcations": n["bifurcations"],
                    "PSNR": fmt(ps, 2), "SSIM": fmt(ss, 3)}
            notes = [f"Device: {config.DEVICE}", "Enhanced image source: " + ("GAN (" + str(meta.get("trained_on")) + ")" if S.gan is not None else "traditional pipeline only (no GAN checkpoint)"), # type: ignore
                     f"GAN time: {S.gan_time:.2f}s" if S.gan_time else "GAN not run", "Minutiae: crossing-number method on skeletonised ridges, min-distance filtered",
                     "Original image preserved unmodified."]
            rows = [["Image", "Endings", "Bifurcations", "PSNR", "SSIM"], ["Selected", n["endings"], n["bifurcations"], fmt(ps, 2), fmt(ss, 3)]]
            pdf = rp.build_report(info, {"Original": pp.letterbox(S.orig), "Enhanced": best, "Minutiae (candidates)": mn.draw_minutiae(best, m)}, rows, notes)
            (config.OUT/"reports").mkdir(parents=True, exist_ok=True); (config.OUT/"reports"/f"{S.aid}.pdf").write_bytes(pdf)
            pd.DataFrame([info]).to_csv(config.HISTORY_CSV, mode="a", header=not config.HISTORY_CSV.exists(), index=False)
            S.pdf = pdf; st.success("Report generated.")
        if S.get("pdf"): st.download_button("Download PDF", S.pdf, f"{S.aid}.pdf", "application/pdf")
        if config.HISTORY_CSV.exists(): st.subheader("Analysis history"); st.dataframe(pd.read_csv(config.HISTORY_CSV), hide_index=True)
