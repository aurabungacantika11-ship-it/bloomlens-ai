import csv, html, io, re
import joblib, numpy as np, pandas as pd, streamlit as st
import sklearn
from scipy import sparse
from bl import VerbMax, suggest, LV as LV_EXPECTED  # noqa: F401  (VerbMax diperlukan agar model bisa dimuat)

st.set_page_config(page_title="BloomLens AI", page_icon="🔍", layout="centered")

NAMA = {"L2": "Memahami", "L3": "Menerapkan", "L4": "Menganalisis", "L5": "Mengevaluasi", "L6": "Mencipta"}
WARNA = {"L2": "#3B82F6", "L3": "#10B981", "L4": "#F59E0B", "L5": "#EF4444", "L6": "#8B5CF6"}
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


def analyze(text, niat):
    """Analisis lengkap satu kalimat."""
    P, pred_l, margin_a = predict_many([text])
    p, pred, margin = P[0], pred_l[0], float(margin_a[0])
    x = feats([text])
    coef = clf.coef_[LV.index(pred)]
    xv = x.toarray()[0]
    spans = []
    for tok in re.findall(r"\S+|\s+", text):
        w = re.sub(r"[^\w\-]", "", tok.lower())
        sc = coef[UNI[w]] * xv[UNI[w]] if w in UNI else 0.0
        spans.append((tok, sc))
    sg = []
    if niat != "(tidak diisi)":
        li = niat.split(" ")[0]
        if li != pred:
            def pf(t, li=li):
                q = clf.predict_proba(feats([t]))[0]
                return LV[int(np.argmax(q))], q[LV.index(li)]
            sg = suggest(text, li, vm, pf, k=3)
    return p, pred, margin, spans, vm.explain(text), sg


# ---------------------------------------------------------------- tampilan kecil
esc = html.escape
_MD = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$])")
md_escape = lambda s: _MD.sub(r"\\\1", str(s))


def badge(l):
    return (f'<span style="background:{WARNA[l]};color:#fff;padding:3px 14px;border-radius:999px;'
            f'font-weight:600">{l} · {NAMA[l]}</span>')


def bars_html(rows, rw=64):
    """rows: daftar (label, pecahan 0..1, warna, teks_kanan). Semua angka dari model, label dari kode."""
    out = ['<div style="margin:6px 0 12px 0">']
    for label, frac, color, right in rows:
        w = max(0.0, min(1.0, float(frac))) * 100
        out.append(
            '<div style="display:flex;align-items:center;gap:10px;margin:5px 0">'
            f'<div style="width:128px;font-size:0.9em">{esc(label)}</div>'
            '<div style="flex:1;background:rgba(128,128,128,.22);border-radius:6px;height:16px;overflow:hidden">'
            f'<div style="width:{w:.1f}%;background:{color};height:100%"></div></div>'
            f'<div style="width:{int(rw)}px;text-align:right;font-size:0.9em;white-space:nowrap">{esc(right)}</div></div>')
    out.append("</div>")
    return "".join(out)


def highlight_html(spans):
    out = []
    for tok, sc in spans:
        t = esc(tok)
        if abs(sc) > 0.05:
            a = min(abs(sc) / 2.0, 0.6)
            col = f"rgba(46,160,67,{a:.2f})" if sc > 0 else f"rgba(220,60,60,{a:.2f})"
            out.append(f'<span style="background:{col};border-radius:3px;padding:0 1px">{t}</span>')
        else:
            out.append(t)
    return "".join(out)


def verb_str(verbs):
    return "; ".join(f"{w} → {l if l else '?'}" for w, l in verbs)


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
    ragu = margin < THR
    verbs = [vm.explain(t) for t in texts]
    df = pd.DataFrame({
        "No": np.arange(1, len(texts) + 1),
        "Capaian pembelajaran": texts,
        "Level": [f"{l} {NAMA[l]}" for l in pred],
        "Keyakinan": ["Ragu" if r else "Yakin" for r in ragu],
        "Peluang (%)": [int(round(float(P[i, LV.index(pred[i])]) * 100)) for i in range(len(texts))],
        "Kata kerja terbaca": [verb_str(v) for v in verbs],
    })
    csv = df.copy()
    csv["Capaian pembelajaran"] = csv["Capaian pembelajaran"].map(csv_safe)
    for j, l in enumerate(LV):
        csv[f"Peluang {l} (%)"] = (P[:, j] * 100).round(1)
    return df, csv, pred, ragu


def style_df(df):
    def lv(col):
        return [f"background-color:{WARNA.get(str(v).split()[0], '#888')};color:#fff" for v in col]

    def kk(col):
        return ["background-color:rgba(245,158,11,.30)" if str(v).startswith("Ragu") else "" for v in col]
    return df.style.apply(lv, subset=["Level"]).apply(kk, subset=["Keyakinan"])


def show_table(df):
    try:
        cfg = {"Capaian pembelajaran": st.column_config.TextColumn("Capaian pembelajaran", width="medium")}
        st.dataframe(style_df(df.drop(columns=["No"])), hide_index=True, column_config=cfg)
    except Exception:
        st.dataframe(df.drop(columns=["No"]), hide_index=True)


def render_batch(S):
    df, pred, ragu = S["df"], S["pred"], S["ragu"]
    n = len(pred)
    cnt = {l: pred.count(l) for l in LV}
    lo = cnt["L2"] + cnt["L3"]
    hi = n - lo
    k = int(np.sum(ragu))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah CPMK", n)
    c2.metric("Di L2–L3", f"{lo / n:.0%}")
    c3.metric("Di L4–L6", f"{hi / n:.0%}")
    c4.metric("Ragu", k)
    st.markdown("**Sebaran level**")
    st.markdown(bars_html([(f"{l} {NAMA[l]}", cnt[l] / n, WARNA[l], f"{cnt[l]} ({cnt[l] / n:.0%})") for l in LV]),
                unsafe_allow_html=True)
    st.write(f"**{lo} dari {n} CPMK ({lo / n:.0%})** terbaca di level L2–L3 (memahami / menerapkan) dan "
             f"**{hi} ({hi / n:.0%})** di L4–L6 (menganalisis, mengevaluasi, mencipta).")
    if k:
        st.warning(f"⚠️ {k} kalimat ditandai **ragu**. Pada validasi, tebakan seperti itu hanya benar {pct(AF)}, "
                   "jadi cek manual (kolom Keyakinan berwarna oranye di tabel).")
    if n >= 5 and lo / n >= 0.8:
        st.info("Sebagian besar CPMK ada di level rendah. Kalau mata kuliah ini memang ingin melatih analisis, evaluasi, "
                "atau kreasi, ada baiknya kata kerja CPMK-nya ditinjau. Ini perkiraan model, bukan penilaian mutu mata kuliah.")
    st.markdown("**Hasil per kalimat**")
    show_table(df)
    st.download_button("⬇️ Unduh hasil (CSV)", data=S["csv"].to_csv(index=False).encode("utf-8-sig"),
                       file_name="bloomlens_hasil.csv", mime="text/csv")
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

# ===== UI =====
st.title("🔍 BloomLens AI")
st.caption("Menebak level taksonomi Bloom (L2–L6) dari **capaian pembelajaran** mata kuliah (Indonesia / Inggris / campuran). "
           "Alat bantu, bukan pengganti validasi pakar kurikulum.")
with st.expander("Cara membaca hasil"):
    st.markdown(
        "- **Tebakan** = level Bloom dengan peluang tertinggi.\n"
        "- **Yakin / Ragu** = apakah dua level teratas jauh selisihnya. *Ragu* artinya sebaiknya dicek manual.\n"
        "- **Kata kerja terbaca** = kata kerja yang dipetakan model ke level. Bila ada beberapa, level tertinggi dipakai.\n"
        "- **Sorotan** = hijau mendorong tebakan, merah menolak (perkiraan linear, bukan penjelasan penuh model).")

tab1, tab2, tab3 = st.tabs(["Satu kalimat", "Banyak kalimat (satu mata kuliah)", "Tentang model"])

# ------------------------------------------------------------ tab 1
with tab1:
    if "txt" not in st.session_state:
        st.session_state.txt = ""
    ex = st.selectbox("Contoh kalimat (opsional)", ["(tulis sendiri)"] + EX)
    if ex != "(tulis sendiri)" and st.session_state.get("last_ex") != ex:
        st.session_state.txt = ex
    st.session_state.last_ex = ex
    text = st.text_area("Capaian pembelajaran", key="txt", height=110,
                        placeholder="Mahasiswa mampu menganalisis ...", max_chars=MAX_CHARS)
    niat = st.selectbox("Level yang kamu maksud (opsional)", ["(tidak diisi)"] + [f"{l} ({NAMA[l]})" for l in LV])

    if st.button("Analisis", type="primary", key="btn1"):
        text = text.strip()
        if len(text.split()) < 3:
            st.warning("Tulis minimal satu kalimat capaian pembelajaran.")
        else:
            p, pred, margin, spans, verbs, sg = analyze(text, niat)
            st.markdown(f"### Tebakan: {badge(pred)}", unsafe_allow_html=True)
            st.markdown(bars_html([(f"{LV[i]} {NAMA[LV[i]]}", p[i], WARNA[LV[i]], f"{p[i]:.0%}") for i in range(len(LV))]),
                        unsafe_allow_html=True)
            if verbs:
                st.markdown("🔎 **Kata kerja terbaca:** " + ", ".join(
                    f"*{md_escape(w)}* → {NAMA[l]} ({l})" if l else f"*{md_escape(w)}* → belum dikenal" for w, l in verbs))
            if margin < THR:
                st.warning(f"⚠️ **Model ragu** (selisih dua level teratas hanya {margin:.2f}). "
                           f"Pada validasi, tebakan seperti ini hanya benar {pct(AF)}, jadi sebaiknya dicek manual.")
            else:
                st.success(f"✅ Model cukup yakin (selisih {margin:.2f}). Pada validasi, tebakan seperti ini benar {pct(AC)}.")
            if niat != "(tidak diisi)":
                li = niat.split(" ")[0]
                if li == pred:
                    st.info(f"🎯 Sejalan dengan levelmu: {li} ({NAMA[li]}).")
                else:
                    arah = "lebih rendah" if LV.index(pred) < LV.index(li) else "lebih tinggi"
                    st.error(f"🎯 **Tidak sejalan**: kamu bermaksud {li} ({NAMA[li]}), tetapi kalimat ini terbaca {arah}: {pred} ({NAMA[pred]}).")
                    if sg:
                        st.markdown("✏️ **Saran penulisan ulang** (hanya mengganti kata kerja; cek apakah objek kalimatnya masih masuk akal untuk level itu):")
                        for d in sg:
                            hit = (f"model menebak {li}, peluang {d['prob']:.0%}" if d["hit"]
                                   else f"model masih belum menebak {li}, peluang {d['prob']:.0%}")
                            st.markdown(f"- **{md_escape(d['old'])} → {md_escape(d['new'])}**: “{md_escape(d['text'])}” ({hit}) · "
                                        f"di data latih dipakai pada {d['support']} kalimat, {d['purity']:.0%} berlevel {li}")
            st.markdown("**Kontribusi kata tunggal terhadap tebakan** (hijau mendorong tebakan, merah menolak; linear, bukan penjelasan penuh model):")
            st.markdown(highlight_html(spans), unsafe_allow_html=True)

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
                df, csv, pred, ragu = run_batch(texts)
            st.session_state["batch_res"] = dict(df=df, csv=csv, pred=pred, ragu=ragu, short=short, trunc=trunc, over=over)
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
    st.dataframe(pd.DataFrame({
        "Cara menguji": ["Acak, 5-fold × 5 ulangan", "Institusi yang belum pernah dilihat (19 institusi)"],
        "Baseline TF-IDF + LR": ["0,659 ± 0,014", "0,580"],
        "Model ini": ["0,743 ± 0,010", "0,714"],
        "Hanya kata kerja utama": ["0,719 ± 0,002", "0,726"],
    }), hide_index=True)
    st.caption("Jujur soal batas: di institusi baru, model hanya-kata-kerja (0,726) sedikit lebih tinggi daripada model ini (0,714). "
               "Keunggulan fitur kata kerja tertinggi teruji pada validasi acak, belum terbukti kuat pada institusi baru.")
    st.markdown("#### F1 per level (validasi acak)")
    f1 = {"L2": 0.873, "L3": 0.860, "L4": 0.519, "L5": 0.745, "L6": 0.721}
    st.markdown(bars_html([(f"{l} {NAMA[l]}", f1[l], WARNA[l], f"{f1[l]:.2f} · n={lc.get(l, '?')}") for l in LV], rw=104),
                unsafe_allow_html=True)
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
    st.markdown("#### Tanda “ragu”")
    st.write(f"Model menandai ragu bila selisih dua level teratas kurang dari **{THR:.2f}**. Pada validasi, tebakan yang yakin benar "
             f"{pct(AC)}, sedangkan yang ragu hanya {pct(AF)}.")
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
