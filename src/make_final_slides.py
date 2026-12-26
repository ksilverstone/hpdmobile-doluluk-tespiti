"""Final sunumu (15 dk + 5 dk soru; yönerge R§12) → reports/sunum_final.pptx

    .venv/bin/python src/make_final_slides.py

15 ana slayt + sorular için yedek slaytlar. Her slaytın konuşmacı notunda söylenecek metin var.
Sayılar elle yazılmaz: results/P3/ altındaki kayıtlardan okunur. Grafikler PowerPoint'in kendi grafiğidir (düzenlenebilir);
makaledeki şemalar reports/figures/final/ altından gelir. Yönerge gereği şekil ve tabloların içi İngilizce, slayt metni Türkçe.
"""
import io
import json
import re
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RES, FIG, OUT = ROOT / "results" / "P3", ROOT / "reports" / "figures" / "final", ROOT / "reports" / "sunum_final.pptx"
W, H, M = 13.333, 7.5, 0.55                                     # slayt boyu ve kenar boşluğu (inç)
INK, MUTED, DARK, PLAIN, WHITE, REF = "0B0B0B", "52514E", "2B2A28", "F1F0EC", "FFFFFF", "8B8A85"
MOD = {"Image": ("F2A600", "FDF1D6"), "Environment": ("EE7FAC", "FCE9F1"), "Audio": ("6A4CE2", "E9E4FB")}   # makaledeki renkler
CLS = {"0 people": "2A78D6", "1 person": "EB6834", "2+ people": "1BAF7A"}
rgb = RGBColor.from_string
tr = lambda v, k=3: f"{v:.{k}f}".replace(".", ",")              # Türkçe ondalık virgülü
pct = lambda v: f"%{100 * v:.0f}"

# ---------------------------------------------------------------- sayılar (hepsi kayıtlardan)
T = "img+env+aud"
F = pd.read_csv(RES / "metrics_fold.csv").groupby("model_id")["macro_f1"].mean()
TAB = {n: pd.read_csv(RES / "tables" / f"{n}.csv") for n in ("dataset", "main_results", "ablation")}
STAT = pd.read_csv(RES / "stats.csv").set_index("comparison")
SH = pd.read_csv(RES / "errors" / "class_shares.csv").set_index(["source", "home"])
CM = pd.read_csv(RES / "errors" / "confusion_late.csv", index_col=0)
DK = pd.read_csv(RES / "errors" / "darkness.csv").query("frame == 'none'").set_index("home")
AG = pd.read_csv(RES / "errors" / "modality_agreement.csv").query("fold == 'all'").set_index("modalities_right")
CASE = pd.read_csv(RES / "errors" / "cases.csv").set_index("sample_id").loc["H6_178974"]
CUR = pd.read_csv(RES / "tables" / "training_curves.csv").set_index("model_id")
CUR = CUR[~CUR.index.str.contains("concat|fixed|gated-img.aud|gated-img.env$|gated-env")]      # 12 ana model × 5 kat = 60 eğitim
HOUR, CHANCE = F["baseline_lr_hour"], float(TAB["main_results"].iloc[-1]["Macro-F1"])
UNI = [m for m in F.index if re.match(r"(img|env|aud)_", m)]
FUS = {"Early": f"fuse_early-{T}", "Intermediate": f"fuse_intermediate-{T}", "Late": f"late-{T}", "Gated": f"fuse_gated-{T}"}
FMIN, FMAX = F[list(FUS.values())].min(), F[list(FUS.values())].max()
EMPTY = CM.iloc[0, 0] / CM.iloc[0].sum()                        # boş pencerelerin late füzyonca bilinen oranı
MAIN = STAT.iloc[0]
D = 100 * STAT["delta"]
KEPT3 = int(CUR["folds_min_val_loss_in_first_3"].sum())


def history(m):
    """Seçilen ayarın 5 kattaki eğitim geçmişi → tur başına ortalama eğitim ve doğrulama kaybı."""
    ch = json.loads((RES / "runs" / f"{m}.selected.json").read_text())
    h = [json.loads((RES / "runs" / f"{m}@hp{ch[str(k)]}" / f"fold{k}.json").read_text())["history"] for k in range(5)]
    return {k: [sum(f[e][k] for f in h) / 5 for e in range(20)] for k in ("train_loss", "val_loss")}, h


def below_uniform():
    """60 eğitimin kaçında doğrulama kaybı, üç sınıfa eşit olasılık veren tahminin kaybının (ln 3) altına indi?"""
    return sum(min(e["val_loss"] for e in f) < 1.0986 for m in CUR.index for f in history(m)[1])


# ---------------------------------------------------------------- çizim yardımcıları
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)


def setup():
    """Tema (Arial + proje renkleri) ve tek düzen: başlık + slayt numarası. Kullanılmayan düzenler silinir."""
    part = prs.slide_master.part.part_related_by(RT.THEME)
    x = part.blob.decode()
    x = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', r"\1Arial", x)
    for tag, c in zip(["dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6"],
                      [DARK, PLAIN, *CLS.values(), *(v[0] for v in MOD.values())]):
        x = re.sub(rf"(<a:{tag}>).*?(</a:{tag}>)", rf'\1<a:srgbClr val="{c}"/>\2', x, flags=re.S)
    part._blob = x.encode()
    lay = prs.slide_layouts[5]                                  # "Title Only"
    for l in list(prs.slide_layouts):
        if l is not lay:
            prs.slide_layouts.remove(l)
    for holder in (prs.slide_master, lay):
        for ph in list(holder.placeholders):
            t = ph.placeholder_format.type
            if "TITLE" in str(t):
                ph.left, ph.top, ph.width, ph.height = Inches(M), Inches(.35), Inches(W - 2 * M), Inches(.75)
            elif "SLIDE_NUMBER" in str(t):
                ph.left, ph.top, ph.width, ph.height = Inches(W - M - 1), Inches(7.05), Inches(1), Inches(.3)
            elif holder is lay or "BODY" not in str(t):
                ph._element.getparent().remove(ph._element)
            else:
                ph.left, ph.top, ph.width, ph.height = Inches(M), Inches(1.3), Inches(W - 2 * M), Inches(5.5)
    st = prs.slide_master._element.find(qn("p:txStyles")).find(qn("p:titleStyle")).find(qn("a:lvl1pPr"))
    st.set("algn", "l"); st.find(qn("a:defRPr")).set("sz", "2800"); st.find(qn("a:defRPr")).set("b", "1")
    return lay


LAYOUT = setup()


def new(title, notes, sec=0, dark=False):
    """Yeni slayt: başlık, numara, konuşma notu. sec = planlanan süre (saniye); yedek slaytta 0."""
    s = prs.slides.add_slide(LAYOUT)
    s.shapes.title.text = title
    s.shapes.title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    s.shapes.title.text_frame.margin_left = 0
    no = text(s, W - M - 1, 7.05, 1, .3, str(len(prs.slides)), 11, MUTED, align=PP_ALIGN.RIGHT)
    if dark:
        s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(DARK)
        s.shapes.title.text_frame.paragraphs[0].font.color.rgb = rgb(WHITE)
        no.paragraphs[0].runs[0].font.color.rgb = rgb("BDBBB5")
    head = f"[Süre: {sec // 60} dk {sec % 60:02d} sn]\n" if sec else "[Yedek slayt: yalnız sorulursa aç]\n"
    s.notes_slide.notes_text_frame.text = head + re.sub(r"\s+", " ", notes).strip()
    TIMES.append((sec, len(notes.split())))
    return s


TIMES = []


def text(s, x, y, w, h, lines, size=16, color=INK, bold=False, align=None, anchor=MSO_ANCHOR.TOP, gap=6):
    """Metin kutusu. lines: str ya da liste; liste öğesi (metin, {size, color, bold}) olabilir. **kalın** yazımı desteklenir."""
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    fill(tf, lines, size, color, bold, align, anchor, gap, 0)
    return tf


def fill(tf, lines, size, color, bold=False, align=None, anchor=MSO_ANCHOR.TOP, gap=6, margin=.12):
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(margin); tf.margin_top = tf.margin_bottom = Inches(margin / 2)
    for i, l in enumerate([lines] if isinstance(lines, str) else lines):
        l, o = l if isinstance(l, tuple) else (l, {})
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        if align is not None:
            p.alignment = align
        for j, part in enumerate(l.split("**")):
            if part:
                r = p.add_run(); r.text = part
                r.font.size, r.font.bold = Pt(o.get("size", size)), bool(j % 2) or o.get("bold", bold)
                r.font.color.rgb = rgb(o.get("color", color))


def card(s, x, y, w, h, lines, size=15, face=PLAIN, color=INK, line=None, **k):
    """Yuvarlak köşeli kutu + içinde metin."""
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    c.adjustments[0] = min(.09 / min(w, h), .5)
    c.shadow.inherit = False
    c.fill.solid(); c.fill.fore_color.rgb = rgb(face)
    if line:
        c.line.color.rgb = rgb(line); c.line.width = Pt(1.75)
    else:
        c.line.fill.background()
    fill(c.text_frame, lines, size, color, align=k.pop("align", PP_ALIGN.LEFT), anchor=k.pop("anchor", MSO_ANCHOR.MIDDLE), margin=.18, **k)
    return c


def stat(s, x, y, w, big, small, color=INK, size=38):
    """Büyük sayı + altında açıklama."""
    text(s, x, y, w, .75, big, size, color, True, anchor=MSO_ANCHOR.BOTTOM, gap=0)
    text(s, x, y + .72, w, .8, small, 15, MUTED)


def picture(s, name, x, y, w, h, alt, crop=None):
    """Makale şeklini oranını bozmadan kutuya sığdırır. crop = (üst, alt) piksel oranı."""
    im = Image.open(FIG / f"{name}.png")
    if crop:
        im = im.crop((0, int(crop[0] * im.height), im.width, int(crop[1] * im.height)))
    b = io.BytesIO(); im.save(b, "PNG"); b.seek(0)
    k = min(w / im.width, h / im.height); pw, ph = im.width * k, im.height * k
    p = s.shapes.add_picture(b, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    p._element.nvPicPr.cNvPr.set("descr", alt)


def table(s, x, y, w, rows, widths, size=13, row_h=.38, face=None):
    """Sade tablo: koyu başlık, çizgisiz gövde. face(r, c) → (dolgu, yazı rengi) ya da None."""
    g = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    t = g.table; t.horz_banding = False
    for c, k in enumerate(widths):
        t.columns[c].width = Inches(w * k / sum(widths))
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(row_h)
        for c, v in enumerate(row):
            cell = t.cell(r, c)
            bg, fg = (DARK, WHITE) if r == 0 else (face and face(r, c)) or (WHITE if r % 2 else PLAIN, INK)
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(bg); cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(.03)
            fill(cell.text_frame, str(v), size, fg, bold=r == 0, gap=0, anchor=MSO_ANCHOR.MIDDLE, margin=.08)
    return t


def chart(s, kind, x, y, w, h, cats, series, colors, alt, fmt="0.000", points=None, legend=True, lim=None, title=None, size=12, gap=45, labels=True, unit=None, left=None):
    """PowerPoint'in kendi grafiği. points: tek serili çubukta her çubuğun rengi."""
    d = CategoryChartData(); d.categories = cats
    for n, v in series.items():
        d.add_series(n, v)
    gf = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), d)
    gf._element.nvGraphicFramePr.cNvPr.set("descr", alt)
    ch = gf.chart; ch.font.size, ch.font.color.rgb = Pt(size), rgb(MUTED); ch.has_title = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    va, ca = ch.value_axis, ch.category_axis
    va.major_gridlines.format.line.color.rgb = rgb("E4E3DF"); va.format.line.fill.background()
    ca.format.line.color.rgb = rgb(REF); ca.major_tick_mark = XL_TICK_MARK.NONE; va.major_tick_mark = XL_TICK_MARK.NONE
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if lim:
        va.minimum_scale, va.maximum_scale = lim
    if unit:
        va.major_unit = unit
    if left:                                                    # çizim alanını sabitle: uzun etiketler Keynote'ta kesilmesin
        pa = ch._chartSpace.chart.plotArea
        for old in pa.findall(qn("c:layout")):
            pa.remove(old)
        box = "".join(f'<c:{k} val="{v}"/>' for k, v in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"), ("x", left), ("y", .02), ("w", .97 - left), ("h", .84)))
        pa.insert(0, etree.fromstring(f'<c:layout xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:manualLayout>{box}</c:manualLayout></c:layout>'))
    if title:
        va.has_title = True; va.axis_title.text_frame.text = title
        va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(size); va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    pl = ch.plots[0]
    line = kind == XL_CHART_TYPE.LINE
    if not line:
        pl.gap_width = gap; ca.reverse_order = True             # ilk satır üstte
        va.tick_label_position = XL_TICK_LABEL_POSITION.HIGH    # ters eksende değerler altta kalsın
        stacked = kind == XL_CHART_TYPE.BAR_STACKED
        if stacked:
            pl.overlap = 100
        if labels:
            pl.has_data_labels = True; dl = pl.data_labels
            dl.number_format, dl.number_format_is_linked = fmt, False
            dl.font.size, dl.font.color.rgb = Pt(size), rgb(INK)
            dl.position = XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    for i, se in enumerate(pl.series):
        if line:
            se.smooth = False; se.format.line.color.rgb = rgb(colors[i]); se.format.line.width = Pt(3 if i < 2 else 1.5)
            se.marker.style = XL_MARKER_STYLE.NONE
        else:
            se.invert_if_negative = False
            se.format.fill.solid(); se.format.fill.fore_color.rgb = rgb(colors[i])
            for j, c in enumerate(points or []):
                f = se.points[j].format.fill; f.solid(); f.fore_color.rgb = rgb(c)
    return ch


# ================================================================ ANA SLAYTLAR
s = new("Görülmemiş Evlerde Çok Modlu Doluluk Tespiti", """
Merhaba hocam. Projemin konusu, bir evde o anda kaç kişi olduğunu kamera, ortam sensörleri ve mikrofonla tahmin etmek.
Vizede veriyi hazırlamıştım. Finalde dokuz tek modalite modelini ve dört füzyon yöntemini, modelin hiç görmediği evlerde
karşılaştırdım. Sonucu baştan söyleyeyim: füzyon beklediğim kazancı getirmedi. Bugün bunu nasıl ölçtüğümü ve
nedenini anlatacağım.""", 30, dark=True)
t = s.shapes.title
t.left, t.top, t.width, t.height = Inches(.9), Inches(2.0), Inches(11.5), Inches(.95)
t.text_frame.paragraphs[0].font.size = Pt(38)
text(s, .9, 3.0, 11.5, .9, "Görüntü, ortam ve ses füzyonunun ev bazlı değerlendirilmesi", 22, "E6E4DE")
for i, (m, (c, _)) in enumerate(MOD.items()):
    card(s, .9 + i * 2.05, 4.15, 1.9, .5, {"Image": "Görüntü", "Environment": "Ortam", "Audio": "Ses"}[m], 16, c, INK if i < 2 else WHITE, align=PP_ALIGN.CENTER)
text(s, .9, 5.5, 11.5, 1, ["Kerem Emre Gümüştaş · 231307084", "Derin Öğrenme · Final projesi"], 18, "BDBBB5")

s = new("Hiç görülmemiş bir evde kaç kişi olduğu bilinebilir mi?", """
Evde kimse yokken ısıtmayı kısmak enerji tasarrufu sağlayabilir. Bunun için evde birinin olup olmadığını doğru bilmek gerekiyor.
Tek bir sensör yetmiyor: kamera karanlıkta göremiyor, mikrofon uyuyan kişiyi duymuyor, sıcaklık da çok yavaş değişiyor.
Kör noktaları farklı olduğu için üçünü birleştirmek mantıklı bir fikir. Asıl zor olan şu: böyle bir cihaz, verisi eğitimde hiç olmayan
bir eve takılacak. Bu yüzden bütün modelleri görmedikleri evlerde sınadım. Görevim üç sınıflı sınıflandırma: evde sıfır, bir, ya da iki ve üzeri kişi var.
""", 55)
for i, (m, a, b) in enumerate([("Image", "Görüntü", "Karanlıkta ve görüş alanı dışında kör"), ("Environment", "Ortam sensörleri", "Yavaş değişir, evin ısıtmasından etkilenir"),
                               ("Audio", "Ses", "Sessiz oturan ya da uyuyan kişiyi duymaz")]):
    card(s, M + i * 4.15, 1.45, 3.93, 1.75, [(a, dict(size=20, bold=True)), b], 16, MOD[m][1], line=MOD[m][0])
text(s, M, 3.55, 5.8, .4, "Görev", 20, bold=True)
text(s, M, 4.0, 5.6, 2.4, ["10 saniyelik pencerede evdeki kişi sayısı:", ("0  /  1  /  2+", dict(size=36, bold=True)), "Model test evini eğitimde hiç görmüyor."], 17)
text(s, 6.9, 3.55, 5.9, .4, "Araştırma soruları", 20, bold=True)
text(s, 6.9, 4.0, 5.9, 2.8, ["**1.** Her modalite tek başına ne kadar ayırt ediyor?", "**2.** Füzyon en iyi tek modaliteyi geçiyor mu?",
                            "**3.** Hangi parçanın katkısı var?", "**4.** Bir modalite eksilince ne oluyor, model nerede yanılıyor?"], 17, gap=9)

s = new("Model aynı ana üç kaynaktan bakıyor", """
Burada H4 evinden üç gerçek örnek var; her satır bir sınıf. Solda beş kutunun kameraları: 32'ye 32 piksellik, gri ve bulanık kareler. Pembe çizgiler son 30
dakikanın sıcaklığı ve ışığı. Mor çizgiler 10 saniyelik ses zarfı, yani sesin zaman içindeki şiddeti; konuşma içeriği yok. Örnekleri elle seçmedim: her sınıfın zaman sırasında ortadaki
kaydını aldım. Gözle bakınca bile sınıfları ayırmanın zor olduğu görülüyor.""", 45)
picture(s, "fig1_dataset_overview", M, 1.25, W - 2 * M, 4.75, "Three example records of home H4: five camera frames, temperature, light and audio envelope for each class", (.415, 1))
text(s, M, 6.2, W - 2 * M, .7, "Kareler 32 × 32 piksel ve gri. Ortam verisi son 30 dakikayı, görüntü ve ses yalnız 10 saniyeyi kapsıyor.", 16, MUTED)

ds = TAB["dataset"]; hd, tot = ds.iloc[:-1], ds.iloc[-1]; C3 = list(CLS)
s = new("Sınıflar toplamda dengeli, evden eve çok farklı", """
Veri setinin adı HPDmobile; altı evde toplanmış, açık lisanslı bir veri. 152 günden, dakikada bir pencere alarak yaklaşık 219 bin örnek elde ettim.
Dakikada bir aldım, çünkü yan yana pencereler neredeyse aynı. Toplamda sınıflar dengeli ama evlere bakınca durum değişiyor: H1'de çoğunlukla iki ve üzeri kişi var, H6'da ise hiç yok.
Bu fark sonuçları anlamak için önemli. Bir sınırlılık da etiketler: kişi sayısı giriş çıkış kayıtlarından geliyor ve ayrıca doğrulanmamış.""", 55)
chart(s, XL_CHART_TYPE.BAR_STACKED, M, 1.25, 8.2, 5.5, list(hd["Home"]), {c: [float(v) for v in hd[c] / hd["Samples"]] for c in C3}, list(CLS.values()),
      "Class shares per home", '[>=0.03]0%;""', lim=(0, 1), size=14, title="Share of samples in each home")
s.shapes[-1].chart.value_axis.tick_labels.number_format = "0%"; s.shapes[-1].chart.value_axis.tick_labels.number_format_is_linked = False
stat(s, 9.2, 1.4, 3.6, f"{int(tot['Samples']):,}".replace(",", "."), "örnek (dakikada bir pencere)")
stat(s, 9.2, 2.95, 3.6, "6 ev, 152 gün", "HPDmobile, CC0 lisanslı açık veri")
stat(s, 9.2, 4.5, 3.6, " · ".join([pct(tot[c] / tot["Samples"]) for c in C3]), "toplamda 0 / 1 / 2+ kişi payı", size=28)
text(s, 9.2, 6.05, 3.6, .8, "Kişi sayısı etiketi doğrulanmamış; bu bir sınırlılık.", 14, MUTED)

s = new("Test evi eğitimde ve ayar seçiminde hiç görülmüyor", """
Bu slayt projenin en önemli kuralını gösteriyor. Veriyi rastgele bölseydim, bir dakikanın hemen yanındaki dakika eğitime düşerdi ve skorlar sahte biçimde yüksek çıkardı.
Bu yüzden evlere göre böldüm: beş kat var, her katta test evi tamamen dışarıda. Ayarları ayrı bir doğrulama evinde seçtim; test evi yalnız son skoru hesaplamak için kullanıldı. Ölçekleme değerlerini de yalnız
eğitim evlerinden hesapladım. H2 ile H6'yı aynı katta birleştirdim; ikisinde de iki ve üzeri sınıfı neredeyse yok.
""", 55)
fold = [("H1", ["H1"], "H5"), ("H3", ["H3"], "H5"), ("H4", ["H4"], "H5"), ("H5", ["H5"], "H4"), ("H2+H6", ["H2", "H6"], "H5")]
homes = [f"H{i}" for i in range(1, 7)]
train = {5: ["H1", "H3", "H4"]}                                 # tablo folds.tex ile aynı olmalı (check)
grid = [["Fold", *homes]] + [[k + 1, *("Test" if h in t else "Val." if h == v else "Train" for h in homes)] for k, (_, t, v) in enumerate(fold)]
kind = {"Test": ("EB6834", INK), "Val.": ("F9D9C8", INK), "Train": (PLAIN, MUTED)}
table(s, M, 1.4, 7.6, grid, [1] * 7, 16, .72, lambda r, c: kind.get(grid[r][c], (WHITE, INK)))
text(s, M, 5.95, 7.6, .8, "Test: yalnız son skor.  Val.: ayar ve tur seçimi.  Train: eğitim ve ölçekleme.", 15, MUTED)
for i, (a, b) in enumerate([("Rastgele bölme neden yanlış?", "Yan yana dakikalar neredeyse aynı; komşusu eğitimde olan pencere ezberden bilinir."),
                            ("Ana ölçüt: Macro-F1", "Her sınıfın F1'i ayrı hesaplanır, sonra ortalaması alınır. Büyük sınıf skoru şişiremez."),
                            ("İki referans", f"Rastgele tahmin {tr(CHANCE)}. Yalnız günün saatine bakan basit model {tr(HOUR)}.")]):
    card(s, 8.55, 1.4 + i * 1.75, 4.23, 1.58, [(a, dict(size=17, bold=True)), b], 14, gap=4)

mr = TAB["main_results"].set_index("Configuration")
s = new("Her modaliteye üç model, toplam dokuz model", """
Yönerge her modalite için iki model istiyordu, ben üçer tane denedim. Görüntüde ResNet-50 klasik evrişimli ağ; ViT ve Swin ise Transformer. Bu üçü ImageNet'te önceden eğitilmişti.
Ortam ve ses zaman serisi olduğu için TCN, PatchTST ve TST kullandım, bunları sıfırdan eğittim. TCN çok küçük bir model, seksen bin parametresi var; ResNet yirmi üç milyon.
Böylece hem evrişimli ağlarla Transformer'ları, hem küçük modelle büyük modeli karşılaştırabildim. Hepsini aynı bölmeyle ve aynı seçim kuralıyla eğittim.""", 55)
rows = [["Modality", "Model", "Type", "Params (M)", "Input", "Weights"]]
for m, ms in {"Image": [("ResNet-50", "CNN"), ("ViT-S/16", "Transformer"), ("Swin-T", "Transformer")], "Environment": [("TCN", "Convolution"), ("PatchTST", "Transformer"), ("TST", "Transformer")],
              "Audio": [("TCN", "Convolution"), ("PatchTST", "Transformer"), ("TST", "Transformer")]}.items():
    rows += [[m, n, ty, f"{float(mr.loc[f'{m} – {n}', 'Params (M)']):.2f}", {"Image": "1 frame per hub", "Environment": "last 30 min", "Audio": "10 s envelope"}[m],
              "ImageNet" if m == "Image" else "from scratch"] for n, ty in ms]
table(s, M, 1.35, 8.4, rows, [1.35, 1.2, 1.35, 1.1, 1.55, 1.3], 14, .5, lambda r, c: (MOD[rows[r][0]][1], INK))
for i, (a, b) in enumerate([("Neden bu modeller?", "Evrişimli ağ ile Transformer'ı, küçük ile büyük modeli aynı veride karşılaştırmak için."),
                            ("Seçim yalnız doğrulamada", "Dört öğrenme hızı, 20 tur; doğrulama evinde en iyi tur saklandı."), ("300 eğitim", "Colab'da L4 GPU ile yaklaşık 31 saat.")]):
    card(s, 9.3, 1.35 + i * 1.72, 3.48, 1.56, [(a, dict(size=16, bold=True)), b], 14, gap=4)

s = new("Early en başta, late en sonda birleştiriyor", """
Şimdi dört füzyon yöntemi. Şemalarda koyu kutu, modalitelerin birleştiği yeri gösteriyor. Early füzyonda birleşme en başta: her modaliteden basit özetler çıkarıyorum,
toplam 215 sayıyı yan yana koyup tek bir ağa veriyorum. Late füzyonda ise en sonda: üç model ayrı ayrı karar veriyor, ben olasılıklarını ağırlıklı topluyorum.
Alfa dediğim bu ağırlıkları doğrulama evinde 231 seçenek arasından seçtim. Late'in avantajı basit olması; dezavantajı, modeller birbirinin ara bilgisini hiç görmüyor.""", 60)
for i, (n, a, b) in enumerate([("fig4_early_fusion", "Early", "Özetler yan yana konur, tek ağ öğrenir"), ("fig6_late_fusion", "Late", "Üç ayrı karar, ağırlıklı toplam")]):
    text(s, M + i * 6.3, 1.2, 5.9, .45, f"**{a}:** {b}", 17)
    picture(s, n, M + i * 6.3, 1.75, 5.9, 4.75, f"{a} fusion diagram")
text(s, M, 6.65, 11, .4, "Koyu kutu: birleşme noktası", 14, MUTED)

s = new("Intermediate ara katmanda, gated ağırlıkla birleştiriyor", """
Intermediate füzyonda birleşme ortada. Çapraz dikkat denen yapıyla her modalite, diğer ikisinin ara temsillerine bakıyor; yani ses, görüntünün hangi parçasının işine yaradığını öğrenebiliyor.
Gated füzyonda ise küçük bir kapı ağı var. Her örnek için hangi modaliteye ne kadar güveneceğine kendisi karar veriyor; ağırlıkların toplamı bir. Örneğin karanlıkta görüntünün ağırlığını
düşürmesini bekleriz. Eksik modalitenin ağırlığı sıfır oluyor. Eğitimde bazen bir modaliteyi bilerek gizledim ki model tek kaynağa bağımlı kalmasın.""", 60)
for i, (n, a, b) in enumerate([("fig5_intermediate_fusion", "Intermediate", "Her modalite ötekilere bakar"), ("fig7_gated_fusion", "Gated", "Kapı, güveni örneğe göre paylaştırır")]):
    text(s, M + i * 6.3, 1.2, 5.9, .45, f"**{a}:** {b}", 17)
    picture(s, n, M + i * 6.3, 1.7, 5.9, 5.0, f"{a} fusion diagram", (0, .945))
text(s, M, 6.75, 11, .35, "Koyu kutu: birleşme noktası", 14, MUTED)

names = [c for c in mr.index if not c.startswith("Reference")]
val = [float(mr.loc[c, "Macro-F1"].split()[0]) for c in names]
s = new("Hiçbir derin model yalnız saate bakan modeli geçemedi", f"""
Ana sonuç bu. Çubuklar, görülmemiş evlerdeki Macro-F1'in beş kat ortalaması. Rastgele tahmin {tr(CHANCE)} alıyor. Tek modaliteler {tr(F[UNI].min(), 2)} ile {tr(F[UNI].max(), 2)} arasında, füzyonlar {tr(FMIN, 2)} ile {tr(FMAX, 2)} arasında;
yani rastgele düzeyindeler ya da altındalar. Yalnız günün saatine bakan basit model ise {tr(HOUR, 2)} alıyor, hepsinden iyi. En yüksek derin model ses TST ama onu en iyi diye sunmuyorum: doğrulamada ses modellerinin
en düşüğüydü. Testte yüksek çıktı diye seçseydim hile olurdu. Karşılaştırma için doğrulamanın seçtiği ortam TCN'sini kullandım. En iyi füzyonum ondan {tr(abs(D.iloc[0]), 1)} puan geride.""", 75)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, M, 1.15, 8.3, 5.85, [*names, "Random guess", "Hour-only model"], {"Macro-F1": [*val, CHANCE, round(HOUR, 3)]}, [REF],
      "Mean Macro-F1 of 13 configurations and two references on unseen homes", lim=(0, .5), points=[*(MOD.get(n.split(" –")[0], (DARK,))[0] for n in names), REF, CLS["0 people"]],
      title="Macro-F1 on unseen homes (mean of five folds)", size=13, gap=35, unit=.1, left=.27)
s.shapes[-1].chart.value_axis.tick_labels.number_format = "0.0"; s.shapes[-1].chart.value_axis.tick_labels.number_format_is_linked = False
stat(s, 9.3, 1.4, 3.5, tr(HOUR), "yalnız günün saati (lojistik regresyon)", CLS["0 people"])
stat(s, 9.3, 3.0, 3.5, tr(CHANCE), "rastgele tahmin")
stat(s, 9.3, 4.35, 3.5, f"{tr(FMIN)}–{tr(FMAX)}", "dört füzyon")
text(s, 9.3, 5.85, 3.5, 1.1, "Ses TST'nin 0,335'i başarı değil: rastgele düzeyde ve doğrulamada seçilmedi.", 14, MUTED)

hist, _ = history(FUS["Gated"]); ln3 = below_uniform()
s = new("Eğitim evleri öğreniliyor, bilgi yeni eve taşınmıyor", f"""
Peki neden böyle oldu? Bu grafik gated füzyonun eğitimi. Koyu çizgi eğitim evlerindeki hata: sürekli düşüyor, yani model öğreniyor. Turuncu çizgi hiç görmediği doğrulama evindeki hata: düşmek yerine artıyor.
Buna aşırı öğrenme deniyor. Öteki modellerde de durum benzer: 60 eğitimin {KEPT3}'inde en iyi nokta ilk üç turda geldi. Buna karşı 20 turun sonundaki modeli değil, doğrulama evinde en iyi olan turu sakladım. Büyük olasılıkla model
evin kendisine özgü şeyleri öğreniyor; kutunun yeri, odanın ışığı, ısıtma düzeni gibi. Bunlar başka eve taşınmıyor.""", 60)
chart(s, XL_CHART_TYPE.LINE, M, 1.25, 8.2, 5.6, [str(i) for i in range(1, 21)], {"Training homes": hist["train_loss"], "Validation home": hist["val_loss"], "Uniform guess (ln 3)": [1.0986] * 20},
      [DARK, CLS["1 person"], REF], "Training and validation loss of gated fusion over 20 epochs", size=14, title="Gated fusion: loss (mean of five folds)")
ax = s.shapes[-1].chart; ax.value_axis.tick_labels.number_format, ax.value_axis.tick_labels.number_format_is_linked = "0.0", False
ax.category_axis.has_title = True; ax.category_axis.axis_title.text_frame.text = "Epoch"
r = ax.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font; r.size, r.bold = Pt(14), False
stat(s, 9.2, 1.4, 3.6, f"{KEPT3} / 60", "eğitimde doğrulama hatası en düşük değerini ilk 3 turda aldı")
stat(s, 9.2, 3.2, 3.6, f"{ln3} / 60", "eğitimde doğrulama hatası eşit olasılıklı tahminin altına indi")
text(s, 9.2, 5.05, 3.6, 1.7, "Önlem: son tur değil, doğrulama evinde en iyi tur kullanıldı. Yine de tek doğrulama evi gürültülü bir ölçü.", 15, MUTED)

ab = TAB["ablation"].set_index("comparison"); keep = [k for k in ab.index if " only" not in k]
lab = ["A1  remove image", "A1  remove environment", "A1  remove audio", "A2  no cross-attention", "A3  fixed gate", "A5  equal late weights"]
assert len(keep) == 6
s = new("Hiçbir parçanın katkısı kesin olarak gösterilemedi", f"""
Ablation, modelden bir parçayı çıkarıp ne değiştiğine bakmak demek. Çubuk sağdaysa o parça işe yaramış, soldaysa zarar vermiş görünüyor. A1'de modaliteleri çıkardım: görüntüyü ya da ortamı çıkarınca skor biraz arttı.
Ama bundan görüntü zararlı diyemem, çünkü bu fark büyük ölçüde tek bir evden, H4'ten geliyor. A2'de çapraz dikkat {tr(ab['mean_pp'].iloc[6], 1)} puan kazandırdı, en olumlu sonuç bu; ama beş katın üçünde olumlu, ikisinde olumsuz.
A3'te öğrenilen kapı ile sabit ağırlık arasında belirgin bir fark çıkmadı. A5'te seçtiğim late ağırlıkları eşit ağırlıktan iyi çıkmadı.""", 65)
v = [round(float(ab.loc[k, "mean_pp"]), 1) for k in keep]
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, M, 1.25, 7.4, 5.5, lab, {"Difference": v}, [DARK], "Mean ablation differences in percentage points", "0.0", lim=(-4, 4), size=14, gap=60, unit=2, left=.33,
      points=[DARK if x > 0 else "B9B7B1" for x in v], title="Full − variant (pp); right: the part helps")
s.shapes[-1].chart.value_axis.tick_labels.number_format = "0"; s.shapes[-1].chart.value_axis.tick_labels.number_format_is_linked = False
for i, (a, b) in enumerate([("A1 · Modalite", f"Eksi farkın büyük kısmı H4 evinden. H4 çıkarılınca görüntünün farkı {tr(v[0], 1).replace('-', '−')}'den +{tr(ab.loc[keep[0], ['H1', 'H3', 'H5', 'H2+H6']].astype(float).mean(), 1)}'e geliyor (sonradan bakıldı)."),
                            ("A2 · Çapraz dikkat", "En olumlu fark, ama 3 katta artı, 2 katta eksi."), ("A3 ve A5 · Ağırlıklar", "Öğrenilen kapı sabit ağırlığı, seçilmiş ağırlık eşit ağırlığı belirgin geçmedi.")]):
    card(s, 8.25, 1.35 + i * 1.75, 4.53, 1.58, [(a, dict(size=17, bold=True)), b], 14, gap=4)

s = new("Planlanan 13 farkın hiçbiri istatistiksel olarak anlamlı değil", f"""
Bu farklar şans eseri mi, diye sınadım. Yan yana dakikalar birbirine çok benzediği için örnekleri değil, günleri karıştırdım: elimde 219 bin bağımsız örnek değil, 152 gün var. Nokta farkı, çizgi yüzde 95 güven aralığını gösteriyor.
En üstteki ana karşılaştırmada late füzyon eksi {tr(abs(D.iloc[0]), 1)} puan ve aralığı sıfırı içeriyor. Çok karşılaştırma yaptığım için p değerlerini Holm yöntemiyle düzelttim; 13'ünün hiçbiri anlamlı değil. Bu, modeller eşit demek değil; fark olduğuna kanıt
bulamadım demek. Alttaki gri iki satır ise açık: saat modeli yaklaşık 10-11 puan önde.""", 60)
picture(s, "forest", M, 1.15, W - 2 * M, 5.3, "Forest plot of 15 paired differences with 95% confidence intervals and Holm-corrected p values")
text(s, M, 6.5, 11.2, .45, "Test: günleri eşli değiştiren permütasyon. Aralık bootstrap'ten geldiği için sıfırı dışlayıp p > 0,05 olabilir.", 14, MUTED)

s = new("Model çoğu evi tek bir sınıfa yığıyor", f"""
Peki bir model rastgeleden nasıl düşük olabilir? Cevap bu grafikte. Her ev için üstteki çubuk gerçek dağılım, alttaki late füzyonun tahminleri. H6'da iki ve üzeri kişi hiç yok, ama model yüzde {100 * SH.loc[('late', 'H6'), '2']:.0f} oranında iki ve üzeri diyor.
H1'de ise tam tersi, çoğuna boş diyor. Rastgele tahmin sınıfları eşit dağıtır; tahminini yanlış sınıfa yığan model onun altına düşer. İkinci sorun karanlık: kamera karesi yoksa model H6'da yüzde {100 * DK.loc['H6', 'share_2plus_late']:.0f} oranında
kalabalık diyor. Muhtemelen eğitim evlerinden gece herkes evdedir ilişkisini öğrendi. Boş pencerelerin de yalnız yüzde {100 * EMPTY:.0f}'ini tanıyor.""", 65)
cats, ser = [], {c: [] for c in C3}
for h in homes:
    for src, l in (("true", "true"), ("late", "predicted")):
        cats.append(f"{h}  {l}")
        for i, c in enumerate(C3):
            ser[c].append(float(SH.loc[(src, h), str(i)]))
chart(s, XL_CHART_TYPE.BAR_STACKED, M, 1.15, 8.3, 5.85, cats, ser, list(CLS.values()), "True and predicted class shares of late fusion in each unseen home", '[>=0.05]0%;""', lim=(0, 1), size=13, gap=25)
s.shapes[-1].chart.value_axis.tick_labels.number_format = "0%"; s.shapes[-1].chart.value_axis.tick_labels.number_format_is_linked = False
stat(s, 9.3, 1.4, 3.5, pct(EMPTY), "boş pencerelerin doğru bilinen payı")
stat(s, 9.3, 3.0, 3.5, pct(DK.loc["H6", "share_2plus_late"]), "H6'da kamera karesi yokken “2+” denme oranı (gerçekte %0)", CLS["2+ people"])
stat(s, 9.3, 4.85, 3.5, pct(AG.loc[0, "share"]), "pencerelerde üç modalite birden yanlış; füzyonun düzeltecek bilgisi yok")

assert (CASE["pred_img"], CASE["pred_env"], CASE["pred_aud"], CASE["pred_late"], CASE["y"]) == (2, 2, 2, 2, 0)
s = new("Örnek çıktı: boş evde üç modalite birden “2+” diyor", f"""
[DEMO: reports/demo.html sunumdan önce tarayıcıda açık olsun, "Slayt 14 örneği" düğmesine bas. Açılmazsa aynı şeyi bu slayttan anlat.]
Bu, modelin gerçek bir çıktısı: H6 evi, 1 Kasım, saat 17.09. Evde kimse yok, ama late füzyon yüzde {100 * CASE['conf']:.0f} güvenle iki ve üzeri kişi diyor. Üç modalite de aynı yanlışa gidiyor: ortam neredeyse
yüzde yüz emin, ses de oldukça emin; görüntü kararsız. [Ortam ile sesin kutusunu kapat.] Yalnız görüntüyü bıraksam bile karar değişmiyor; kaynakların hepsi yanılınca füzyonun düzeltecek bir bilgisi kalmıyor.
[Alttaki şeridi göster.] Bütün gün boyunca da model iki ve üzeri demiş. Bu örneği işime geldiği için seçmedim: kuralı örneklere bakmadan yazdım, boş evlerdeki en emin hata bu.""", 75)
picture(s, "err_cases_confident", M, 1.2, W - 2 * M, 3.05, "Input and class probabilities of sample H6_178974", (0, .345))
for i, (m, k, a) in enumerate([("Image", "img", "Görüntü"), ("Environment", "env", "Ortam"), ("Audio", "aud", "Ses")]):
    card(s, M + i * 2.75, 4.65, 2.55, 1.3, [(a, dict(size=16, bold=True)), f"“2+” olasılığı: {tr(CASE[f'{k}_p2'], 2)}"], 15, MOD[m][1], line=MOD[m][0], gap=3)
card(s, M + 3 * 2.75 + .2, 4.65, W - 2 * M - 3 * 2.75 - .2, 1.3, [("Late füzyon: 2+", dict(size=18, bold=True)), f"güven {tr(CASE['conf'], 2)}; gerçek: 0 kişi"], 15, DARK, WHITE, gap=3)
text(s, M, 6.25, 12, .6, "Örnek, bakılmadan önce yazılan kuralla seçildi: boş evlerdeki en emin hata. Canlı demo: reports/demo.html", 14, MUTED)

s = new("Sonuç: önce evden eve taşınan bilgi gerekiyor", f"""
Toparlarsam: tek modaliteler yeni evde kişi sayısını ayırt edemedi. Füzyonun daha iyi olduğuna kanıt bulamadım, çünkü birleştirdiğim üç kaynak da yeni evde zayıftı. Yalnız saate bakan model hepsini geçti. En önemli sınırlılığım da bu:
saati derin modellere kısayol olur diye vermemiştim, bu büyük olasılıkla yanlış bir karardı. Sonradan dört modelle denedim, skor biraz arttı ama yetmedi. Diğer sınırlılıklar altı ev, tek doğrulama evi ve tek tohum. Bir daha yapsam daha büyük
ağ yerine önce girdiyi değiştirirdim: saat, daha uzun geçmiş ve her evin kendi normaline göre ölçekleme. Dinlediğiniz için teşekkürler, sorularınızı alabilirim.""", 60, dark=True)
for i, (a, ls) in enumerate([("Ne bulundu?", ["Tek modalite yeni evde yetmedi", f"Füzyon en iyi tek modeli geçmedi ({tr(D.iloc[0], 1).replace('-', '−')} puan)", f"Yalnız saat: {tr(HOUR)}, hepsinden iyi"]),
                             ("Sınırlılıklar", ["Saat derin modellere verilmedi", "Altı ev, tek doğrulama evi, tek tohum", "Kişi sayısı etiketi doğrulanmamış"]),
                             ("Sırada ne var?", ["Saat ve daha uzun geçmiş girdisi", "Evin kendi normaline göre ölçekleme", "Birkaç günlük etiketle yeni eve uyarlama"])]):
    card(s, M + i * 4.15, 1.6, 3.93, 3.4, [(a, dict(size=21, bold=True, color="F2A600")), *ls], 18, "3D3B38", WHITE, anchor=MSO_ANCHOR.TOP, gap=14)
text(s, M, 5.6, 12, .5, "Teşekkürler. Sorularınız?", 22, "E6E4DE", True)
NMAIN = len(prs.slides)

# ================================================================ YEDEK SLAYTLAR (sorular için)
s = new("Yedek: Ham veriden model girdisine", """
Soru: Ön işlemede ne yaptın? Bütün sensörleri aynı 10 saniyelik ızgaraya yerleştirdim. İmkânsız değerleri, örneğin yüzde 3284 nemi, eksik saydım; bir dakikaya kadar olan boşlukları doldurdum. Dakikada bir pencere aldım. Ses değerleri çok çarpıktı,
logaritma alarak düzelttim. Ölçeklemenin ortalama ve sapmasını yalnız eğitim evlerinden hesapladım, böylece test evinden bilgi sızmadı.""")
picture(s, "fig2_preprocessing", M, 1.15, 8.7, 5.75, "Six preprocessing steps with raw and processed examples")
text(s, 9.55, 1.5, 3.25, 5, ["**Hizalama:** tek 10 sn ızgarası", "**Temizleme:** imkânsız değer eksik sayılır, 1 dakikaya kadar boşluk doldurulur", "**Eksik veri:** satır silinmez, maskeyle işaretlenir",
                             "**Ölçekleme:** yalnız eğitim evlerinden"], 16, gap=14)

cols = ["Macro-F1", "Accuracy", "Balanced acc.", "ROC-AUC", "PR-AUC", "Params (M)", "Training (min/fold)"]
full = [["Configuration", *cols[:-1], "Min / fold"]] + [[k.replace("uniform random", "random"), *("–" if pd.isna(x) else str(x) for x in r)] for k, r in zip(mr.index, mr[cols].to_numpy())]
s = new("Yedek: Bütün ölçütler", """
Soru: Doğruluk oranın kaç? Yaklaşık yüzde 34 ile 41 arası, ama doğruluk burada yanıltıcı: evlerin sınıf dağılımı farklı, çoğunluk sınıfını söyleyen model bile yüksek görünebilir. Bu yüzden ana ölçüt Macro-F1.
Soru: ROC-AUC ne diyor? 0,50 yazı tura demek. Ortam modelleri 0,55 ile 0,59 arasında, yani az da olsa bilgi taşıyor; görüntü ve ses 0,50 civarında. Büyük model daha iyi değil: 0,08 milyon parametreli TCN, 25 milyonluk füzyonla aynı düzeyde.""")
table(s, M, 1.2, W - 2 * M, full, [2.5, 1.35, 1.35, 1.35, 1.35, 1.35, 1.2, 1.0], 12, .335,
      lambda r, c: (MOD[full[r][0].split(" –")[0]][1] if full[r][0].split(" –")[0] in MOD else PLAIN if full[r][0].startswith("Fusion") else WHITE, INK))
text(s, M, 6.72, 11, .3, "Görülmemiş evler, beş katın ortalaması ± standart sapması.", 12, MUTED)

s = new("Yedek: Karışıklık matrisleri ve ROC / PR eğrileri", """
Soru: AUC neden 0,50'nin altında? Bu eğrilerde beş test katı birleşik. Modelin verdiği olasılıklar evden eve kaydığı için birleşik değer daha da düşüyor: boş ev sınıfında birleşik 0,34, katlara ayrı ayrı bakınca ortalama 0,48, yani yazı tura düzeyi.
Makalede ikisini de verdim. Karışıklık matrisinde late füzyonun boş evlere çoğunlukla iki ve üzeri dediği görülüyor.""")
picture(s, "err_confusion", M, 1.3, 6.2, 3.2, "Confusion matrices of late fusion, environment TCN and hour-only model")
picture(s, "roc_pr", 7.0, 1.2, 5.8, 5.6, "ROC and precision-recall curves")
text(s, M, 4.8, 6.0, 1.9, [f"Late füzyon boş pencerelerin **{pct(EMPTY)}**'ini tanıyor, **{pct(CM.iloc[0, 2] / CM.iloc[0].sum())}**'sına “2+” diyor.", "Boş ev AUC'si: birleşik 0,34, kat ortalaması 0,48. İkisi de 0,50'yi geçmiyor."], 16, gap=10)

s = new("Yedek: Saati neden vermedin, başka ne denedin?", """
Soru: Saati neden modele vermedin? Modelin sensörlere bakmadan yalnız saate güveneceğinden çekindim. Sonradan bunun büyük olasılıkla yanlış olduğunu gördüm: saat kullanım anında bilinen bir bilgi, sızıntı değil. Dört modelle denedim; doğrulamada 0,025 arttı ama önceden
yazdığım 0,030 eşiğini geçmedi. Ana sonuçları değiştirmedim. Soru: Neden eşiği önceden yazdın? Sonucu gördükten sonra kural koymak, işime geleni seçmek olurdu. Bu tablodaki denemelerin hiçbiri kuralını tam sağlamadı, hepsini makalenin ekinde açıkça yazdım.""")
rows = [["Experiment", "Rule written before (val.)", "Result", "Decision"], ["Home-wise scaling", "≥ +0.020", "+0.0196 per run", "Borderline, not adopted"], ["30 min history (image, audio)", "≥ +0.030 and ≥ random + 0.05", "+0.020 to +0.043; level too low", "Not met"],
        ["Home-balanced loss", "≥ +0.020", "+0.010", "Not met"], ["Hub shuffling", "≥ +0.020", "+0.004", "Not met"], ["Hour of day as input", "≥ +0.030", "+0.025 (test +0.028)", "Not met"]]
extra = (ROOT / "reports/makale/tables/extra.tex").read_text()
assert all(k in extra for k in ("+0.0196", "+0.043", "+0.010", "+0.004", "+0.025", "+0.028"))
table(s, M, 1.4, W - 2 * M, rows, [2.6, 2.8, 2.8, 2.2], 16, .62)
text(s, M, 5.5, 12, 1.3, ["Hepsi ilk test sonuçları görüldükten sonra tasarlandı; karar kuralı her denemeden önce yazıldı.", "Sayılar: doğrulama evinde Macro-F1 farkı."], 16, MUTED)

s = new("Yedek: Eğitim ayarları ve iki eğitim turu", """
Soru: Hiperparametreleri nasıl seçtin? Tek modalite modellerinde dört öğrenme hızı denedim; en iyi değer aralığın ucundaysa bir adım daha denedim. Seçimi yalnız doğrulama evinde yaptım. Soru: Neden iki tur var? İlk turda öğrenme hızı takvimini eğitimin gerçekte sürdüğünden uzun kurmuştum. Hatayı
ilk test sonuçlarını gördükten sonra fark ettim; bütün modelleri baştan eğittim ve yeni turun ana sonuç olacağına eğitimden önce karar verdim. İki turda da hiçbir derin model saat modelini geçmedi, ama modellerin sırası değişti. Bu yüzden en iyi model şu demek güvenilir değil.""")
card(s, M, 1.4, 6.0, 4.7, [("Ayarlar", dict(size=20, bold=True)), "**Kayıp:** sınıf ağırlıklı çapraz entropi", "**Eniyileme:** AdamW, OneCycle takvimi", "**Süre:** 20 tur, tur başına 12.000 örnek", "**Öğrenme hızı:** 4 aday; uçtaysa bir adım daha",
                          "**Seçim:** doğrulama evinde en yüksek Macro-F1", "**Tohum:** 42–46, her ayar bir kez"], 18, anchor=MSO_ANCHOR.TOP, gap=17)
first = {re.sub(r"\s*--\s*", " – ", l.split("&")[0].strip()): [x.strip() for x in l.split("&")[1:3]] for l in (ROOT / "reports/makale/tables/first_round.tex").read_text().splitlines() if l.count("&") == 4}
rows = [["Configuration", "First round", "Final"]] + [[k.replace("Env.", "Environment"), *first[k]] for k in ("Env. – TCN", "Env. – TST", "Audio – PatchTST", "Audio – TST", "Fusion – Early", "Fusion – Intermediate", "Fusion – Late", "Fusion – Gated", "Hour-only LR")]
table(s, 7.0, 1.4, 5.78, rows, [2.6, 1.3, 1.1], 15, .47)
text(s, 7.0, 6.25, 5.78, .5, "Macro-F1, beş katın ortalaması. Tamamı: makale Ek D.", 14, MUTED)

s = new("Yedek: Kapı ağırlıkları ne söylüyor?", """
Soru: Gated füzyon hangi modaliteye güvendi? Ortalama ağırlıklar birbirine yakın: ortam 0,38, görüntü 0,35, ses 0,28. Kamera karesi yokken görüntünün ağırlığı 0,37'den 0,28'e iniyor, yani yön beklediğim gibi. Ama doğru ve yanlış tahminlerde ağırlıklar neredeyse aynı;
kapı doğru modaliteyi seçmeyi öğrenmiş görünmüyor. Bu ağırlıklar neden sonuç açıklaması olarak okunmamalı. Soru: Bir modalite kapanırsa ne olur? Skor en çok 2,8 puan düşüyor, ama zaten rastgele düzeyde olduğu için buna dayanıklılık demiyorum.""")
picture(s, "err_gates", M, 1.3, 7.8, 5.2, "Gate weights per test home with and without camera frames")
G = pd.read_csv(RES / "errors" / "gates.csv").set_index(["group", "gate"])["mean"]
stat(s, 8.9, 1.5, 3.9, " / ".join(tr(G["all", k], 2) for k in ("img", "env", "aud")), "ortalama ağırlık: görüntü / ortam / ses", size=28)
stat(s, 8.9, 3.2, 3.9, f"{tr(G['any camera frame', 'img'], 2)} → {tr(G['no camera frame', 'img'], 2)}", "görüntünün ağırlığı, kamera karesi yokken")
text(s, 8.9, 4.9, 3.9, 1.6, "Doğru ve yanlış tahminlerde ağırlıklar neredeyse aynı (en çok 0,01 fark).", 16, MUTED)

s = new("Yedek: Bütün modellerin eğitim eğrileri", """
Soru: Aşırı öğrenme yalnız gated modelde mi? Hayır. Düz çizgi eğitim, kesikli çizgi doğrulama kaybı. On iki modelin hepsinde eğitim kaybı düşüyor, doğrulama kaybı ise genelde düşmüyor. Ses modellerinde eğitim kaybı da yüksek kalıyor; 10 saniyelik ses zarfı kişi sayısı için az bilgi taşıyor gibi görünüyor.""")
picture(s, "fig8_training_curves", M, 1.15, W - 2 * M, 5.85, "Training and validation curves of the 12 main models")

bib = (ROOT / "reports/makale/refs.bib").read_text()
def ref(key):
    """refs.bib'den kısa künye: ilk yazar, yıl, başlık."""
    e = re.split(r"\n@", bib[bib.index("{" + key + ","):])[0]
    g = lambda f: re.sub(r"[{}\\]", "", re.search(rf"\b{f}=\{{(.*?)\}}(?=, \w+=|\}}?\s*$)", e, re.S).group(1))
    a = [x.split(",")[0].strip() for x in g("author").split(" and ")]
    return f"{a[0] + ' ve ark.' if len(a) > 2 else ' ve '.join(a)} ({g('year')}). {g('title')}."
keys = re.findall(r"@\w+\{([^,]+),", bib)
want = [k for p in ("jacoby2021dataset", "iea", "lu2010", "pang", "chae", "kumari", "he20", "dosov", "liu20", "bai", "nie", "zerveas", "arevalo", "neverova", "holm") for k in keys if k.lower().startswith(p)]
s = new("Yedek: Temel kaynaklar", "Kaynakların tamamı makalede. Vize raporundaki kaynakları finalde tek tek yeniden kontrol ettim ve iki ifadeyi düzelttim: Lu'nun yüzde 28 tasarrufu ölçüm değil benzetim sonucu; Pang'ın değeri de yalnız bir yaz sezonuna ait.")
text(s, M, 1.3, W - 2 * M, 5.6, [ref(k) for k in want], 14, gap=7)

# ================================================================ bitiriş
def finish():
    """Keynote, notlu dosyada presentation.xml'de notesMasterIdLst ister (python-pptx yazmıyor); sonra kaydet ve denetle."""
    pres = prs.part._element
    rid = prs.part.relate_to(prs.notes_master.part, RT.NOTES_MASTER)
    lst = etree.Element(qn("p:notesMasterIdLst")); etree.SubElement(lst, qn("p:notesMasterId")).set(qn("r:id"), rid)
    pres.find(qn("p:sldMasterIdLst")).addnext(lst)
    prs.core_properties.title, prs.core_properties.author = "Görülmemiş Evlerde Çok Modlu Doluluk Tespiti", "Kerem Emre Gümüştaş"
    prs.save(OUT)
    # bölme tablosu makaledekiyle aynı mı?
    tex = (ROOT / "reports/makale/tables/folds.tex").read_text()
    for k, (t, _, v) in enumerate(fold):
        assert f"{k + 1} & {t} & {v} & " in tex, t
    sec, words = sum(t for t, _ in TIMES[:NMAIN]), sum(w for t, w in TIMES[:NMAIN])
    for i, (t, w) in enumerate(TIMES[:NMAIN]):
        print(f"slayt {i + 1:2d}: {t:3d} sn, {w:3d} sözcük → {60 * w / t:.0f} sözcük/dk")
    print(f"{NMAIN} ana + {len(prs.slides) - NMAIN} yedek slayt; plan {sec // 60}:{sec % 60:02d}, {words} sözcük ({60 * words / sec:.0f}/dk) → {OUT}")
    assert sec <= 15 * 60


finish()
