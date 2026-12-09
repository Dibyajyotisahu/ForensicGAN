"""Colourful forensic-style PDF report (ReportLab). Same API as before: build_report(info, images, metrics_rows, notes)."""
from io import BytesIO
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image as RLImage, KeepTogether)

NAVY, TEAL, CORAL = colors.HexColor("#0B1F4B"), colors.HexColor("#1F6F78"), colors.HexColor("#E07A5F")
RED, GREEN, BLUE, PURPLE = colors.HexColor("#D62839"), colors.HexColor("#2E9E5B"), colors.HexColor("#2F6FDE"), colors.HexColor("#7B4FD6")
AMBER, AMBER_BG, LIGHT, GREY = colors.HexColor("#F4A300"), colors.HexColor("#FFF4DB"), colors.HexColor("#F2F6FB"), colors.HexColor("#6B7280")
W = A4[0] - 3*cm

DISCLAIMER = ("RESEARCH PROTOTYPE - NOT A CERTIFIED FORENSIC SYSTEM. This report does not establish identity or a "
              "fingerprint match. GAN-enhanced images may contain generated (non-observed) detail; minutiae shown are "
              "automatically detected CANDIDATES. Image-quality metrics are not forensic accuracy measures, and a higher "
              "minutiae count does not imply better quality. All findings require verification by a qualified human "
              "examiner against the preserved original image.")

def _p(txt, size=9, color=colors.black, bold=False, align=0, lead=None):
    return Paragraph(txt, ParagraphStyle("x", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
                                         textColor=color, alignment=align, leading=lead or size*1.3))

def _img(a, w):
    if a.ndim == 3: a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", a)
    return RLImage(BytesIO(buf.tobytes()), width=w, height=a.shape[0]/a.shape[1]*w)

def _heading(num, title, color=TEAL):
    t = Table([[_p(str(num), 11, colors.white, True, TA_CENTER), _p(title.upper(), 11, NAVY, True)]], colWidths=[0.9*cm, W-0.9*cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), color), ("BACKGROUND", (1, 0), (1, 0), LIGHT),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t

def _banner(info):
    left = [_p("FORENSICGAN", 24, colors.white, True), _p("GAN-Based Latent Fingerprint Enhancement &amp; Analysis", 9, colors.HexColor("#9FD8DD"))]
    right = [_p("ANALYSIS REPORT", 12, colors.white, True, TA_RIGHT), _p("ID: " + str(info.get("Analysis ID", "-")), 8.5, colors.HexColor("#9FD8DD"), False, TA_RIGHT),
             _p(str(info.get("Date/time", "")), 8.5, colors.HexColor("#9FD8DD"), False, TA_RIGHT)]
    t = Table([[left, right]], colWidths=[W*0.58, W*0.42])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LINEBELOW", (0, 0), (-1, -1), 4, TEAL),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
    return t

def _status_strip():
    t = Table([[_p("RESEARCH PROTOTYPE  |  CANDIDATE FINDINGS ONLY  |  HUMAN EXAMINER VERIFICATION REQUIRED", 8, colors.HexColor("#5A3A00"), True, TA_CENTER)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AMBER_BG), ("BOX", (0, 0), (-1, -1), 0.8, AMBER),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t

def _kpis(info):
    items = [("RIDGE ENDINGS", info.get("Ridge endings", "-"), RED), ("BIFURCATIONS", info.get("Bifurcations", "-"), GREEN),
             ("PSNR (dB)", str(info.get("PSNR", "N/A")).replace(" (no reference)", ""), BLUE), ("SSIM", str(info.get("SSIM", "N/A")).replace(" (no reference)", ""), PURPLE)]
    cw = (W - 3*0.3*cm) / 4; cells = []
    for lab, val, col in items:
        cells.append([_p(str(val), 20, colors.white, True, TA_CENTER, 24), _p(lab, 7.5, colors.white, True, TA_CENTER)])
    t = Table([cells], colWidths=[cw]*4)
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]
    for i, (_, _, col) in enumerate(items): style += [("BACKGROUND", (i, 0), (i, 0), col), ("LINEAFTER", (i, 0), (i, 0), 6, colors.white)]
    t.setStyle(TableStyle(style)); return t

def _case_table(info):
    skip = {"Ridge endings", "Bifurcations", "PSNR", "SSIM"}
    kv = [(k, v) for k, v in info.items() if k not in skip]
    if len(kv) % 2: kv.append(("", ""))
    rows = [[_p(a, 8, TEAL, True), _p(str(b), 8.5), _p(c, 8, TEAL, True), _p(str(d), 8.5)] for (a, b), (c, d) in zip(kv[0::2], kv[1::2])]
    t = Table(rows, colWidths=[W*0.17, W*0.33, W*0.17, W*0.33])
    t.setStyle(TableStyle([("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT]), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DEEA")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t

def _gallery(images):
    n = max(1, len(images)); cw = W / n; iw = min(5.6*cm, cw - 0.5*cm); caps = [TEAL, BLUE, RED, PURPLE]
    imgs = [Table([[_img(a, iw)]], colWidths=[iw+0.2*cm], style=[("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#C9D3E0")), ("ALIGN", (0, 0), (-1, -1), "CENTER")]) for a in images.values()]
    labels = [_p(k.upper(), 7.5, colors.white, True, TA_CENTER) for k in images]
    t = Table([imgs, labels], colWidths=[cw]*n, rowHeights=[None, 0.55*cm])
    st = [("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for i in range(n): st.append(("BACKGROUND", (i, 1), (i, 1), caps[i % 4]))
    t.setStyle(TableStyle(st)); return t

def _legend():
    t = Table([[_p("<font color='#D62839'>&#9679;</font> Red circle = ridge ending (CN=1)", 8), _p("<font color='#2E9E5B'>&#9679;</font> Green circle = bifurcation (CN=3)", 8),
                _p("Markers are automatically detected candidates", 8, GREY)]], colWidths=[W*0.3, W*0.3, W*0.4])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)])); return t

def _metrics(rows):
    data = [[_p(str(c), 8, colors.white, True, TA_CENTER) for c in rows[0]]] + [[_p(str(c), 8.5, align=TA_CENTER) for c in r] for r in rows[1:]]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3E0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t

def _amber_box(txt):
    t = Table([[_p(txt, 8.5, colors.HexColor("#4A3300"), lead=12)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AMBER_BG), ("LINEBEFORE", (0, 0), (0, -1), 4, AMBER),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t

def _signoff():
    rows = [[_p("Examiner name", 8, TEAL, True), "", _p("Signature", 8, TEAL, True), ""],
            [_p("Date", 8, TEAL, True), "", _p("Result verified?", 8, TEAL, True), _p("[  ] Yes    [  ] No    [  ] Partly", 8.5)]]
    t = Table(rows, colWidths=[W*0.17, W*0.33, W*0.17, W*0.33], rowHeights=[0.9*cm, 0.9*cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9AA8BA")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (0, -1), LIGHT), ("BACKGROUND", (2, 0), (2, -1), LIGHT)]))
    return t

def build_report(info: dict, images: dict, metrics_rows: list, notes: list) -> bytes:
    """info: key->value pairs; images: caption->ndarray; metrics_rows: list of lists (first = header)."""
    buf = BytesIO(); aid = str(info.get("Analysis ID", ""))
    def deco(c, d):
        c.saveState(); c.setStrokeColor(TEAL); c.setLineWidth(1.5); c.line(1.5*cm, 1.3*cm, A4[0]-1.5*cm, 1.3*cm)
        c.setFont("Helvetica", 7.5); c.setFillColor(GREY)
        c.drawString(1.5*cm, 0.8*cm, f"ForensicGAN research prototype  |  {aid}  |  Not valid as identification evidence")
        c.drawRightString(A4[0]-1.5*cm, 0.8*cm, f"Page {d.page}"); c.restoreState()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5*cm, rightMargin=1.5*cm, topMargin=1.3*cm, bottomMargin=1.8*cm, title="ForensicGAN Report", author="ForensicGAN")
    gap = lambda h=8: Spacer(1, h)
    S = [_banner(info), _status_strip(), gap(10), _kpis(info), gap(12),
         _heading(1, "Case & image details"), _case_table(info), gap(12)]
    if images:
        S += [KeepTogether([_heading(2, "Image evidence", BLUE), gap(6), _gallery(images), gap(4), _legend()]), gap(12)]
    S += [KeepTogether([_heading(3, "Evaluation summary", PURPLE), gap(6), _metrics(metrics_rows), gap(4),
                        _p("N/A means no genuine reference image or ground-truth annotation was supplied; no value is estimated. "
                           "Quality indicators are not forensic accuracy, and a higher minutiae count does not mean better quality.", 7.5, GREY)]), gap(12)] # type: ignore
    S += [_heading(4, "Processing details", GREEN), gap(4)] + [_p("&bull; " + str(n), 9, lead=13) for n in notes] + [gap(12)]
    S += [KeepTogether([_heading(5, "Limitations & verification disclaimer", CORAL), gap(6), _amber_box(DISCLAIMER)]), gap(12)]
    S += [KeepTogether([_heading(6, "Examiner verification (to be completed by a human)", NAVY), gap(6), _signoff()])]
    doc.build(S, onFirstPage=deco, onLaterPages=deco); return buf.getvalue()