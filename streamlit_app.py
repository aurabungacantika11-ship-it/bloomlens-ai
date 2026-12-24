import csv, html, io, re
import joblib, numpy as np, pandas as pd, streamlit as st
import sklearn
from scipy import sparse
from bl import VerbMax, suggest, LV as LV_EXPECTED  # noqa: F401  (VerbMax diperlukan agar model bisa dimuat)

st.set_page_config(page_title="BloomLens AI", page_icon=":material/stairs:", layout="centered")

NAMA = {"L2": "Memahami", "L3": "Menerapkan", "L4": "Menganalisis", "L5": "Mengevaluasi", "L6": "Mencipta"}
# Level Bloom berurutan, jadi warnanya satu keluarga: makin tinggi makin gelap.
WARNA = {"L2": "#A9C6E8", "L3": "#7BA5D6", "L4": "#4F84C0", "L5": "#2F66A3", "L6": "#17406F"}
TEKS_DI_ATAS = {"L2": "#17202B", "L3": "#17202B", "L4": "#FFFFFF", "L5": "#FFFFFF", "L6": "#FFFFFF"}
MAX_CHARS = 600      # panjang maksimum satu kalimat
MAX_ROWS = 200       # jumlah maksimum kalimat pada mode banyak kalimat
MAX_FILE = 1_000_000  # 1 MB

# ---------------------------------------------------------------- model
@st.cache_resource
def load():
    M = joblib.load("bloomlens_model.joblib")
    vec, vm, clf = M["vec"], M["vm"], M["clf"]
    LV = list(clf.classes_)
    assert LV == LV_EXPECTED, f"Urutan kelas model {LV} tidak sama dengan urutan Bloom {LV_EXPECTED}"
    uni = {w: i for i, w in enumerate(vec.get_feature_names_out()) if " " not in w}
    return M, vec, vm, clf, LV, uni


M, vec, vm, clf, LV, UNI = load()
META = M.get("meta", {}) or {}
THR, AF, AC = M["margin_thr"], M.get("acc_flag"), M.get("acc_conf")
pct = lambda x: f"±{x:.0%}" if x is not None else "(tidak tersedia)"


def feats(texts):
    """Fitur untuk satu atau banyak kalimat (daftar teks)."""
    return sparse.hstack([vec.transform(texts), vm.transform(texts)]).tocsr()


def predict_many(texts):
    P = clf.predict_proba(feats(texts))
    top = np.argsort(-P, axis=1)
    idx = np.arange(len(texts))
    pred = [LV[i] for i in top[:, 0]]
    margin = P[idx, top[:, 0]] - P[idx, top[:, 1]]
    return P, pred, margin


def check(text, margin):
    """Kapan hasil tidak boleh dipercaya begitu saja. Mengembalikan (kata_kerja, daftar_alasan)."""
    verbs = vm.explain(text)
    reasons = []
    if margin < THR:
        reasons.append("dua level teratas berdekatan")
    unknown = [w for w, l in verbs if not l]
    if unknown:
        reasons.append("kata kerja belum dikenal: " + ", ".join(unknown))
    if not verbs:
        reasons.append("kata kerja tidak terbaca")
    return verbs, reasons


def contributions(text, pred, k=6):
    """Model ini linear: skor sebuah level = jumlah (bobot x nilai fitur). Ambil suku yang paling besar."""
    x = feats([text]).toarray()[0]
    c = clf.coef_[LV.index(pred)] * x
    names = list(vec.get_feature_names_out())
    n = len(names)
    names = [f"frasa “{t}”" for t in names]
    names += [f"kata kerja tertinggi di kalimat: {l} {NAMA[l]}" for l in LV] + ["tidak ada kata kerja yang dikenal"]
    order = [i for i in np.argsort(-np.abs(c)) if abs(c[i]) > 0.05][:k]
    return [(names[i], float(c[i]), i >= n) for i in order]


def analyze(text, niat):
    """Analisis lengkap satu kalimat."""
    P, pred_l, margin_a = predict_many([text])
    p, pred, margin = P[0], pred_l[0], float(margin_a[0])
    verbs, reasons = check(text, margin)
    li = None if niat == NO_TARGET else niat.split(" ")[0]
    sg = []
    if li and li != pred:
        def pf(t, li=li):
            q = clf.predict_proba(feats([t]))[0]
            return LV[int(np.argmax(q))], q[LV.index(li)]
        sg = suggest(text, li, vm, pf, k=3)
    return dict(text=text, p=p, pred=pred, margin=margin, verbs=verbs, reasons=reasons, target=li, sg=sg,
                why=contributions(text, pred))

# ---------------------------------------------------------------- komponen tampilan
esc = html.escape
CSS = """<style>
.block-container{max-width:820px;padding-top:3rem}
.bl-head h1{font-size:2rem;margin:0;padding:0;letter-spacing:-.02em}
.bl-head p{margin:.35rem 0 0;color:#4B5768}
.bl-facts{display:flex;flex-wrap:wrap;gap:6px 22px;margin-top:.8rem;padding:.7rem 0;border-top:1px solid #DDE2EA;border-bottom:1px solid #DDE2EA;font-size:.88rem;color:#4B5768}
.bl-facts b{color:#17202B}
.bl-verdict{margin-top:.6rem;font-size:1.7rem;font-weight:700;letter-spacing:-.01em}
.bl-status{border-left:4px solid;padding:.55rem .9rem;margin:.6rem 0 1rem;font-size:.95rem;border-radius:0 6px 6px 0}
.bl-ok{border-color:#2E7D5B;background:#EEF7F2}
.bl-check{border-color:#B7791F;background:#FDF6E7}
.bl-ladder{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;align-items:end;margin:.4rem 0 1rem}
.bl-step{text-align:center;font-size:.8rem;color:#4B5768}
.bl-well{height:110px;display:flex;align-items:flex-end;background:#F3F5F8;border-radius:6px;overflow:hidden;border:2px solid transparent}
.bl-fill{width:100%}
.bl-pred .bl-well{border-color:#17202B}
.bl-pred{color:#17202B;font-weight:700}
.bl-target .bl-well{border:2px dashed #B7791F}
.bl-chip{display:inline-block;border:1px solid #C5CDD9;border-radius:6px;padding:2px 10px;margin:0 6px 6px 0;font-size:.9rem}
.bl-unknown{border:1px dashed #B7791F;background:#FDF6E7}
.bl-row{display:flex;gap:12px;align-items:center;margin:4px 0;font-size:.9rem}
.bl-row .l{flex:0 0 46%}
.bl-row .t{flex:1;background:#F3F5F8;border-radius:4px;height:10px;overflow:hidden}
.bl-row .t div{height:100%}
.bl-row .v{flex:0 0 96px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.bl-sg{border:1px solid #DDE2EA;border-radius:8px;padding:.7rem .9rem;margin-bottom:.5rem}
.bl-sg small{color:#4B5768}
.bl-label{font-weight:600;margin:1.1rem 0 .4rem}
</style>"""


def label(t):
    st.html(f'<div class="bl-label">{esc(t)}</div>')


def bars_html(rows):
    """rows: daftar (label, pecahan 0..1, warna, teks_kanan)."""
    return "".join(
        f'<div class="bl-row"><div class="l">{esc(a)}</div><div class="t"><div style="width:{max(0.0, min(1.0, float(f))) * 100:.1f}%;background:{c}"></div></div>'
        f'<div class="v">{esc(r)}</div></div>' for a, f, c, r in rows)


def ladder_html(p, pred, target):
    out = []
    for i, l in enumerate(LV):
        cls = "bl-step" + (" bl-pred" if l == pred else "") + (" bl-target" if l == target and l != pred else "")
        out.append(f'<div class="{cls}"><div>{p[i]:.0%}</div><div class="bl-well"><div class="bl-fill" style="height:{p[i] * 100:.1f}%;background:{WARNA[l]}"></div></div>'
                   f'<div>{l}<br>{NAMA[l]}</div></div>')
    return '<div class="bl-ladder">' + "".join(out) + "</div>"


def verb_str(verbs):
    return "; ".join(f"{w} → {l if l else '?'}" for w, l in verbs)


def render_one(R):
    pred, li = R["pred"], R["target"]
    st.html(f'<div class="bl-verdict">{pred} · {NAMA[pred]}</div>')
    if R["reasons"]:
        extra = f" Pada validasi, tebakan yang dua levelnya berdekatan hanya benar {pct(AF)}." if R["margin"] < THR else ""
        st.html(f'<div class="bl-status bl-check"><b>Perlu dicek manual</b>: {esc("; ".join(R["reasons"]))}.{extra}</div>')
    else:
        st.html(f'<div class="bl-status bl-ok"><b>Model cukup yakin.</b> Pada validasi, tebakan dengan keyakinan seperti ini benar {pct(AC)}.</div>')
    st.html(ladder_html(R["p"], pred, li))
    if li:
        if li == pred:
            st.html(f'<div>Sejalan dengan level yang kamu maksud ({li} {NAMA[li]}).</div>')
        else:
            arah = "lebih rendah" if LV.index(pred) < LV.index(li) else "lebih tinggi"
            st.html(f'<div>Kamu bermaksud <b>{li} {NAMA[li]}</b> (garis putus-putus), tetapi kalimat ini terbaca {arah}.</div>')
    if R["verbs"]:
        label("Kata kerja yang terbaca")
        st.html("".join(
            f'<span class="bl-chip">{esc(w)} → {l} {NAMA[l]}</span>' if l else
            f'<span class="bl-chip bl-unknown">{esc(w)} → belum dikenal</span>' for w, l in R["verbs"]))
    if R["sg"]:
        label("Usulan penulisan ulang")
        for d in R["sg"]:
            hit = "model membacanya sebagai" if d["hit"] else "model belum membacanya sebagai"
            st.html(f'<div class="bl-sg"><div>{esc(d["text"])}</div><small>{esc(d["old"])} → {esc(d["new"])} · {hit} {li} (skor {d["prob"]:.0%}) · '
                    f'di data latih: {d["support"]} kalimat, {d["purity"]:.0%} berlevel {li}</small></div>')
        st.caption("Hanya kata kerja yang diganti, dan skornya berasal dari model yang sama. Pastikan objek kalimatnya masih masuk akal.")
    elif li and li != pred:
        st.caption("Belum ada usulan kata kerja yang cukup kuat di data latih untuk level itu.")
    if R["why"]:
        label(f"Mengapa {pred}? Sinyal terbesar pada skor level ini")
        top = max(abs(v) for _, v, _ in R["why"])
        st.html(bars_html([(n, abs(v) / top, "#2E7D5B" if v > 0 else "#B4453A",
                            ("mendorong " if v > 0 else "menahan ") + f"{abs(v):.1f}".replace(".", ",")) for n, v, _ in R["why"]]))
        st.caption("Dihitung langsung dari bobot model linear (bobot × nilai fitur). Ini menjelaskan cara model menghitung, bukan bukti bahwa tebakannya benar.")


# ---------------------------------------------------------------- baca masukan banyak kalimat
_BULLET = re.compile(r"^\s*[-•*·–—]+\s+")
_NUM = re.compile(r"^\s*(?:(?:sub[-\s]?)?cpmk|cpl|clo|lo)?[-\s]?\d{1,2}(?:\.\d{1,2})*\s*[:.)]\s*(?=[A-Za-z])", re.I)


def strip_label(s):
    """Buang nomor / label awalan seperti '1.', '- ', 'CPMK-1:'."""
    for _ in range(2):
        s2 = _NUM.sub("", _BULLET.sub("", s, count=1), count=1)
        if s2 == s:
            break
        s = s2
    return s.strip()


def decode(b):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("latin-1", errors="replace")


def read_table(raw):
    """Baca CSV bertabel (>=2 kolom, judul kolom pendek). Selain itu kembalikan None, dan file dibaca per baris."""
    try:
        sep = csv.Sniffer().sniff(raw[:5000], delimiters=",;\t|").delimiter
        df = pd.read_csv(io.StringIO(raw), sep=sep)
    except Exception:
        return None
    if len(df.columns) < 2 or len(df) == 0:
        return None
    if any(len(str(c)) > 40 or len(str(c).split()) > 3 or re.search(r"\b(mampu|dapat|able|students?|mahasiswa)\b", str(c), re.I)
           for c in df.columns):
        return None  # judul kolom seperti kalimat: berarti file ini daftar kalimat biasa
    return df


def prepare(lines, strip=True):
    out, short, trunc = [], 0, 0
    for s in lines:
        s = " ".join(str(s).split())
        if strip:
            s = strip_label(s)
        if not s:
            continue
        if len(s.split()) < 3:
            short += 1
            continue
        if len(s) > MAX_CHARS:
            s, trunc = s[:MAX_CHARS], trunc + 1
        out.append(s)
    over = max(0, len(out) - MAX_ROWS)
    return out[:MAX_ROWS], short, trunc, over


GUESS = ("cpmk", "capaian", "outcome", "kalimat", "text", "teks", "deskripsi", "description", "clo", "learning")


def guess_col(cols):
    for g in GUESS:
        for c in cols:
            if g in str(c).lower():
                return c
    return cols[0]


def csv_safe(v):
    s = str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def run_batch(texts):
    P, pred, margin = predict_many(texts)
    checks = [check(t, float(m)) for t, m in zip(texts, margin)]
    flag = np.array([bool(r) for _, r in checks])
    df = pd.DataFrame({
        "No": np.arange(1, len(texts) + 1),
        "Capaian pembelajaran": texts,
        "Level": [f"{l} {NAMA[l]}" for l in pred],
        "Status": ["Perlu dicek" if f else "Yakin" for f in flag],
        "Alasan": ["; ".join(r) for _, r in checks],
        "Kata kerja terbaca": [verb_str(v) for v, _ in checks],
    })
    out = df.copy()
    for col in ("Capaian pembelajaran", "Alasan", "Kata kerja terbaca"):
        out[col] = out[col].map(csv_safe)
    for j, l in enumerate(LV):
        out[f"Peluang {l} (%)"] = (P[:, j] * 100).round(1)
    out["Catatan dosen"] = ""  # kolom kosong: diisi dosen setelah memeriksa hasil
    return df, out, pred, flag


def style_df(df):
    def lv(col):
        return [f"background-color:{WARNA[str(v).split()[0]]};color:{TEKS_DI_ATAS[str(v).split()[0]]}" for v in col]

    def kk(col):
        return ["background-color:#FDF0D0" if v == "Perlu dicek" else "" for v in col]
    return df.style.apply(lv, subset=["Level"]).apply(kk, subset=["Status"])


def render_batch(S):
    df, pred, flag = S["df"], S["pred"], S["flag"]
    n = len(pred)
    cnt = {l: pred.count(l) for l in LV}
    lo = cnt["L2"] + cnt["L3"]
    k = int(np.sum(flag))
    c1, c2, c3 = st.columns(3)
    c1.metric("Capaian dianalisis", n)
    c2.metric("Terbaca di L4–L6", f"{n - lo} ({(n - lo) / n:.0%})")
    c3.metric("Perlu dicek manual", k)
    label("Sebaran level mata kuliah ini")
    st.html(bars_html([(f"{l} {NAMA[l]}", cnt[l] / n, WARNA[l], f"{cnt[l]} ({cnt[l] / n:.0%})") for l in LV]))
    lc = META.get("level_counts", {"L2": 319, "L3": 455, "L4": 35, "L5": 25, "L6": 76})
    base = (lc["L2"] + lc["L3"]) / sum(lc.values())
    st.caption(f"Pembanding: di data latih, {base:.0%} capaian berada di L2–L3. Sebaran ini adalah tebakan model, bukan penilaian mutu mata kuliah.")
    label("Hasil per kalimat")
    only = st.toggle(f"Tampilkan hanya yang perlu dicek ({k})", key="only_flag", disabled=k == 0)
    view = df[flag] if only and k else df
    st.dataframe(style_df(view.drop(columns=["No"])), hide_index=True,
                 column_order=["Capaian pembelajaran", "Level", "Status", "Alasan", "Kata kerja terbaca"],
                 column_config={"Capaian pembelajaran": st.column_config.TextColumn(width="medium"), "Alasan": st.column_config.TextColumn(width="large")})
    st.download_button("Unduh semua hasil (CSV)", data=S["csv"].to_csv(index=False).encode("utf-8-sig"),
                       file_name="bloomlens_hasil.csv", mime="text/csv", icon=":material/download:")
    notes = []
    if S["short"]:
        notes.append(f"{S['short']} baris terlalu pendek (kurang dari 3 kata) dan dilewati")
    if S["trunc"]:
        notes.append(f"{S['trunc']} kalimat dipotong di {MAX_CHARS} karakter")
    if S["over"]:
        notes.append(f"hanya {MAX_ROWS} kalimat pertama yang dianalisis ({S['over']} lainnya diabaikan)")
    if notes:
        st.caption("Catatan: " + "; ".join(notes) + ".")


SAMPLE = """Mahasiswa mampu menjelaskan konsep dasar basis data relasional.
Mahasiswa mampu memahami prinsip transaksi dan kontrol konkurensi.
Mahasiswa mampu menerapkan normalisasi pada rancangan basis data.
Mahasiswa mampu menganalisis kebutuhan data suatu organisasi dan menyusun ERD.
Mahasiswa mampu mengevaluasi kinerja query dan merancang indeks yang sesuai.
Mahasiswa mampu mengembangkan aplikasi sederhana yang terhubung ke basis data.
Mahasiswa mampu mengkaji peran basis data dalam sistem informasi organisasi."""

EX = ["Mahasiswa mampu menjelaskan konsep graf lanjut meliputi planaritas dan pewarnaan graf.",
      "Mahasiswa mampu secara kritis menganalisis penyebab kegagalan sistem dan mengevaluasi kinerja model.",
      "Mahasiswa mampu merancang dan mengembangkan aplikasi mobile sederhana.",
      "Students are able to evaluate the performance of classification models using RMSE."]

EX_LABEL = ["Memahami (ID)", "Menganalisis (ID)", "Mencipta (ID)", "Mengevaluasi (EN)"]

# ===== UI =====
NO_TARGET = "Tidak diisi"
st.html(CSS)
st.html('<div class="bl-head"><h1>BloomLens</h1><p>Cek level taksonomi Bloom pada capaian pembelajaran mata kuliah, dalam bahasa Indonesia, Inggris, atau campuran.</p>'
        '<div class="bl-facts"><span><b>910</b> capaian dari <b>19</b> institusi</span><span>macro-F1 <b>0,74</b></span>'
        '<span>di institusi baru <b>0,71</b></span><span>level <b>L2–L6</b></span></div></div>')

tab1, tab2, tab3 = st.tabs(["Periksa kalimat", "Audit mata kuliah", "Model dan batasan"])

# ------------------------------------------------------------ tab 1
with tab1:
    if "txt" not in st.session_state:
        st.session_state.txt = ""
    st.caption("Coba contoh (klik satu):")
    cols_ex = st.columns(len(EX))
    for i, (c, e) in enumerate(zip(cols_ex, EX)):
        c.button(EX_LABEL[i], key=f"ex{i}", use_container_width=True,
                 on_click=lambda e=e: st.session_state.update(txt=e, one_res=None))
    text = st.text_area("Capaian pembelajaran", key="txt", height=100,
                        placeholder="Mahasiswa mampu menganalisis ...", max_chars=MAX_CHARS)
    niat = st.selectbox("Level yang kamu maksud (opsional, untuk mendapat usulan penulisan ulang)",
                        [NO_TARGET] + [f"{l} ({NAMA[l]})" for l in LV])
    if st.button("Periksa", type="primary", key="btn1"):
        text = " ".join(text.split())
        if len(text.split()) < 3:
            st.session_state["one_res"] = None
            st.warning("Tulis minimal satu kalimat capaian pembelajaran (3 kata atau lebih).")
        else:
            st.session_state["one_res"] = analyze(text, niat)
    if st.session_state.get("one_res"):
        render_one(st.session_state["one_res"])

# ------------------------------------------------------------ tab 2
with tab2:
    st.write("Tempel daftar capaian pembelajaran **satu mata kuliah** (satu kalimat per baris) atau unggah file `.txt` / `.csv`. "
             f"Maksimal {MAX_ROWS} kalimat. Hasilnya berupa tabel, sebaran level, dan file CSV yang bisa diunduh.")
    if "batch_txt" not in st.session_state:
        st.session_state.batch_txt = ""
    st.button("Isi dengan contoh daftar CPMK", key="btn_sample", on_click=lambda: st.session_state.update(batch_txt=SAMPLE))
    btxt = st.text_area("Daftar capaian pembelajaran", key="batch_txt", height=200,
                        placeholder="Satu capaian pembelajaran per baris...")
    up = st.file_uploader("…atau unggah file (.txt atau .csv, maksimal 1 MB)", type=["txt", "csv"], key="batch_file")
    strip = st.checkbox("Buang nomor / label awalan (mis. “1.” atau “CPMK-1:”)", value=True, key="batch_strip")

    lines, col_note = None, None
    if up is not None:
        if up.size > MAX_FILE:
            st.error("File terlalu besar (maksimal 1 MB).")
        else:
            raw = decode(up.getvalue())
            if up.name.lower().endswith(".csv"):
                cdf = read_table(raw)
                if cdf is not None:
                    cols = list(cdf.columns)
                    col = st.selectbox("Kolom yang berisi capaian pembelajaran", cols,
                                       index=cols.index(guess_col(cols)), key="batch_col")
                    lines = cdf[col].dropna().astype(str).tolist()
                else:
                    lines = raw.splitlines()
            else:
                lines = raw.splitlines()
    else:
        lines = btxt.splitlines()

    if st.button("Analisis semua", type="primary", key="btn_batch"):
        texts, short, trunc, over = prepare(lines or [], strip)
        if not texts:
            st.warning("Belum ada kalimat yang bisa dianalisis. Tulis atau unggah minimal satu capaian pembelajaran (3 kata atau lebih).")
            st.session_state.pop("batch_res", None)
        else:
            with st.spinner("Menganalisis..."):
                df, out, pred, flag = run_batch(texts)
            st.session_state["batch_res"] = dict(df=df, csv=out, pred=pred, flag=flag, short=short, trunc=trunc, over=over)
    if st.session_state.get("batch_res"):
        render_batch(st.session_state["batch_res"])

# ------------------------------------------------------------ tab 3
with tab3:
    ntr = META.get("n_train", 910)
    lc = META.get("level_counts", {"L2": 319, "L3": 455, "L4": 35, "L5": 25, "L6": 76})
    st.markdown("#### Apa ini?")
    st.write(f"Model klasik (TF-IDF + fitur *kata kerja tertinggi* + Logistic Regression) yang dilatih pada **{ntr} capaian pembelajaran** "
             "dari 19 institusi (korpus IndoBloom-AI, rincian sumber ada di laporan proyek). Levelnya L2–L6, tanpa L1, "
             "dan hanya untuk capaian pembelajaran, bukan soal ujian.")
    st.markdown("#### Seberapa akurat? (macro-F1, makin dekat 1 makin baik)")
    st.table(pd.DataFrame({
        "Cara menguji": ["Acak, 5-fold × 5 ulangan", "Institusi yang belum pernah dilihat (19 institusi)"],
        "Baseline TF-IDF + LR": ["0,659 ± 0,014", "0,580"],
        "Model ini": ["0,743 ± 0,010", "0,714"],
        "Hanya kata kerja utama": ["0,719 ± 0,002", "0,726"],
    }).set_index("Cara menguji"))
    st.caption("Jujur soal batas: di institusi baru, model hanya-kata-kerja (0,726) sedikit lebih tinggi daripada model ini (0,714). "
               "Keunggulan fitur kata kerja tertinggi teruji pada validasi acak, belum terbukti kuat pada institusi baru.")
    st.markdown("#### F1 per level (validasi acak)")
    f1 = {"L2": 0.873, "L3": 0.860, "L4": 0.519, "L5": 0.745, "L6": 0.721}
    st.html(bars_html([(f"{l} {NAMA[l]}", f1[l], WARNA[l], f"{f1[l]:.2f} · n={lc.get(l, '?')}") for l in LV]))
    st.write("**L4 (Menganalisis) paling lemah**: contohnya hanya 35 dan sering tertukar dengan L3. "
             "L5 contohnya paling sedikit (25), jadi angkanya juga rapuh.")
    st.markdown("#### Per bahasa (indikatif)")
    st.dataframe(pd.DataFrame({
        "Bahasa": ["Indonesia", "Campuran", "Inggris"],
        "Jumlah kalimat": [462, 246, 202],
        "macro-F1": ["0,75", "0,74", "0,68"],
        "F1 L4": ["0,65", "0,52", "0,11 (hanya 7 contoh)"],
    }), hide_index=True)
    st.caption("Kalimat berbahasa Inggris paling sulit, terutama L4. Contoh L4 Inggris hanya 7, jadi jangan membaca angka ini terlalu pasti.")
    st.markdown("#### Kapan hasil ditandai “perlu dicek”")
    st.write(f"Bila selisih dua level teratas kurang dari **{THR:.2f}**, atau ada kata kerja yang belum dikenal / tidak terbaca. "
             f"Angka validasi berikut hanya untuk aturan selisih: yang yakin benar {pct(AC)}, yang ragu {pct(AF)}.")
    st.markdown("#### Batasan")
    st.markdown(
        "- Label berasal dari anotasi dataset, bukan validasi pakar kurikulum.\n"
        "- Model membaca pola kata, jadi bisa terbawa topik dan tidak benar-benar “mengerti” isi kalimat.\n"
        "- Saran penulisan ulang hanya mengganti kata kerja dan divalidasi oleh model yang sama, bukan oleh pakar.\n"
        "- Data hanya dari 19 institusi, jadi hasil di kampus lain bisa berbeda.")
    with st.expander("Detail teknis"):
        ver_m = META.get("sklearn_version", "tidak tercatat")
        st.write(f"Model dilatih dengan scikit-learn **{ver_m}**, aplikasi ini berjalan dengan **{sklearn.__version__}**. "
                 f"Waktu latih: {META.get('trained_at', 'tidak tercatat')}. Checksum data (md5): {META.get('data_md5', 'tidak tercatat')}.")
        if str(ver_m).split(".")[:2] != sklearn.__version__.split(".")[:2] and ver_m != "tidak tercatat":
            st.warning("Versi scikit-learn model dan aplikasi berbeda. Hasil bisa tidak akurat atau error. "
                       "Samakan versi di requirements.txt dengan versi latih model.")
