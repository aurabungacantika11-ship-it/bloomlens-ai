import csv, html, io, re
import joblib, numpy as np, pandas as pd, streamlit as st
import sklearn
from scipy import sparse
from bl import VerbMax, suggest, LV as LV_EXPECTED  # noqa: F401  (VerbMax diperlukan agar model bisa dimuat)

st.set_page_config(page_title="BloomLens AI", page_icon=":material/stairs:", layout="centered")

NAMA = {"L2": "Memahami", "L3": "Menerapkan", "L4": "Menganalisis", "L5": "Mengevaluasi", "L6": "Mencipta"}
# Level Bloom berurutan, jadi warnanya satu keluarga: makin tinggi makin gelap.
WARNA = {"L2": "#A8CBF0", "L3": "#80ADE3", "L4": "#4F86CC", "L5": "#3A6FB5", "L6": "#2A5A9C"}
TEKS_DI_ATAS = {"L2": "#17202B", "L3": "#17202B", "L4": "#FFFFFF", "L5": "#FFFFFF", "L6": "#FFFFFF"}
MAX_CHARS = 600      # panjang maksimum satu kalimat
MAX_ROWS = 200       # jumlah maksimum kalimat pada mode banyak kalimat
MAX_FILE_MB = 1      # sama dengan .streamlit/config.toml
MAX_FILE = MAX_FILE_MB * 1024 * 1024
TABS = ["Periksa kalimat", "Audit mata kuliah", "Model dan batasan"]
NO_TARGET = "Tidak diisi"
NO_EXAMPLE = "Tulis sendiri"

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


def check(text, p):
    """Kapan hasil tidak boleh dipercaya begitu saja. Mengembalikan (kata_kerja, daftar_alasan)."""
    verbs = vm.explain(text)
    reasons = []
    a, b = np.argsort(-p)[:2]
    if p[a] - p[b] < THR:
        reasons.append(f"model ragu antara {LV[a]} {NAMA[LV[a]]} dan {LV[b]} {NAMA[LV[b]]}")
    unknown = [w for w, l in verbs if not l]
    if unknown:
        reasons.append("model belum mengenal kata kerja " + ", ".join(f"“{w}”" for w in unknown))
    if not verbs:
        reasons.append("kata kerja utamanya tidak ditemukan")
    return verbs, reasons


def contributions(text, pred, k=6):
    """Model ini linear: skor sebuah level = jumlah (bobot x nilai fitur). Ambil suku yang paling besar."""
    x = feats([text]).toarray()[0]
    c = clf.coef_[LV.index(pred)] * x
    names = list(vec.get_feature_names_out())
    n = len(names)
    names = [f"kata “{t}”" for t in names]
    names += [f"kata kerja tingkat {l} {NAMA[l]}" for l in LV] + ["tidak ada kata kerja yang dikenal"]
    order = [i for i in np.argsort(-np.abs(c)) if abs(c[i]) > 0.05][:k]
    return [(names[i], float(c[i]), i >= n) for i in order]


def analyze(text, niat):
    """Analisis lengkap satu kalimat."""
    P, pred_l, margin_a = predict_many([text])
    p, pred, margin = P[0], pred_l[0], float(margin_a[0])
    verbs, reasons = check(text, p)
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
.block-container{max-width:820px;padding-top:2.2rem}
.bl-head{border-bottom:2px solid #1A1D21;padding-bottom:.7rem}
.bl-head h1{font-size:1.9rem;margin:0;padding:0;letter-spacing:-.02em}
.bl-head p{margin:.25rem 0 0;color:#3D444F}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#4B5360;opacity:1}
[data-testid="stMetric"]{border-top:1px solid #1A1D21;padding-top:.4rem}
[data-testid="stMetricValue"],.bl-ladder,.bl-row .v,.bl-num{font-variant-numeric:tabular-nums}
.bl-verdict{margin-top:.2rem;font-size:1.6rem;font-weight:700;letter-spacing:-.01em;border-top:1px solid #C9CDD3;padding-top:.5rem}
.bl-status{border-left:3px solid;padding:.45rem .8rem;margin:.3rem 0 .2rem;font-size:.95rem}
.bl-ok{border-color:#2E7D5B;background:#EAF5EF}
.bl-check{border-color:#9A6212;background:#FBF1DF}
.bl-unsure .bl-fill{opacity:.45}
.bl-unsure .bl-step div:first-child{font-weight:400}
.bl-ladder{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;align-items:end;margin:.3rem 0}
.bl-step{text-align:center;font-size:.8rem;line-height:1.3;color:#4B5360}
.bl-well{height:52px;display:flex;align-items:flex-end;background:#EEF0F2;border:2px solid transparent}
.bl-fill{width:100%}
.bl-pred{color:#1A1D21;font-weight:700}
.bl-pred .bl-well{border-color:#1A1D21}
.bl-target .bl-well{border:2px dashed #9A6212}
.bl-chip{display:inline-block;border:1px solid #9AA1AC;padding:1px 9px;margin:0 6px 4px 0;font-size:.9rem}
.bl-unknown{border:1px dashed #9A6212;background:#FBF1DF}
.bl-row{display:flex;gap:12px;align-items:center;margin:4px 0;font-size:.9rem}
.bl-row .l{flex:0 0 46%}
.bl-row .t{flex:1;background:#EEF0F2;height:8px;overflow:hidden}
.bl-row .t div{height:100%}
.bl-row .v{flex:0 0 96px;text-align:right;white-space:nowrap}
.bl-sg{border-top:1px solid #C9CDD3;padding:.55rem 0}
.bl-sg small{color:#4B5360}
.bl-label{font-weight:600;font-size:.95rem;margin:.6rem 0 .3rem}
</style>"""


# Saat pindah tab, gulir kembali ke atas supaya sisa posisi tab sebelumnya tidak terbawa.
SCROLL_JS = """<script>
if (!window.__blScroll) {
  window.__blScroll = true;
  document.addEventListener("click", function (e) {
    if (e.target.closest('[role="tab"], .st-key-btn_send button')) {
      setTimeout(function () {
        const main = document.querySelector('[data-testid="stMain"]');
        if (main) main.scrollTo(0, 0);
        window.scrollTo(0, 0);
      }, 60);
    }
  }, true);
}
</script>"""


def pick_example():
    ex = st.session_state.contoh
    if ex != NO_EXAMPLE:
        st.session_state.txt = EX[ex]


def send_to_check(text):
    """Salin satu baris audit ke tab pertama, lalu langsung periksa."""
    st.session_state.update(txt=text, checked=text, contoh=NO_EXAMPLE, niat=NO_TARGET, tabs=TABS[0])


def label(t):
    st.html(f'<div class="bl-label">{esc(t)}</div>')


def bars_html(rows):
    """rows: daftar (label, pecahan 0..1, warna, teks_kanan)."""
    return "".join(
        f'<div class="bl-row"><div class="l">{esc(a)}</div><div class="t"><div style="width:{max(0.0, min(1.0, float(f))) * 100:.1f}%;background:{c}"></div></div>'
        f'<div class="v">{esc(r)}</div></div>' for a, f, c, r in rows)


def ladder_html(p, pred, target, unsure=False):
    out = []
    for i, l in enumerate(LV):
        cls = "bl-step" + (" bl-pred" if l == pred else "") + (" bl-target" if l == target and l != pred else "")
        out.append(f'<div class="{cls}"><div>{p[i]:.0%}</div><div class="bl-well"><div class="bl-fill" style="height:{p[i] * 100:.1f}%;background:{WARNA[l]}"></div></div>'
                   f'<div>{l}<br>{NAMA[l]}</div></div>')
    return f'<div class="bl-ladder{" bl-unsure" if unsure else ""}">' + "".join(out) + "</div>"


def verb_str(verbs):
    return "; ".join(f"{w} → {l if l else '?'}" for w, l in verbs)


def strength(v, top):
    r = abs(v) / top
    size = "kuat" if r >= 0.5 else "sedang" if r >= 0.2 else "lemah"
    return ("mendukung, " if v > 0 else "melawan, ") + size


def render_one(R):
    pred, li, unsure = R["pred"], R["target"], bool(R["reasons"])
    st.html(f'<div class="bl-verdict">{"Mungkin " if unsure else ""}{pred} · {NAMA[pred]}</div>')
    if unsure:
        st.html(f'<div class="bl-status bl-check"><b>Jangan langsung dipakai, cek sendiri.</b> Alasannya: {esc("; ".join(R["reasons"]))}.</div>')
    else:
        st.html('<div class="bl-status bl-ok"><b>Model cukup yakin.</b> Saat diuji, tebakan seyakin ini benar sekitar 9 dari 10 kali.</div>')
    if R["verbs"]:
        st.html('<div><span class="bl-label">Kata kerja yang ditemukan:</span> ' + "".join(
            f'<span class="bl-chip">{esc(w)} → {l} {NAMA[l]}</span>' if l else
            f'<span class="bl-chip bl-unknown">{esc(w)} → belum dikenal</span>' for w, l in R["verbs"]) + "</div>")
    st.caption(f"Margin {R['margin'] * 100:.0f} poin: jarak antara dua level teratas. "
               f"Di bawah {THR * 100:.0f} poin, model dianggap ragu.")
    label("Kecondongan model per level")
    st.html(ladder_html(R["p"], pred, li, unsure))
    st.caption("Angka di atas tiap kotak bukan jaminan benar.")
    if li:
        if li == pred:
            st.html(f'<div>Sesuai dengan level yang kamu tuju ({li} {NAMA[li]}).</div>')
        else:
            arah = "lebih rendah" if LV.index(pred) < LV.index(li) else "lebih tinggi"
            st.html(f'<div>Kamu menuju <b>{li} {NAMA[li]}</b> (kotak putus-putus), tetapi kalimat ini terbaca {arah}.</div>')
    if R["sg"]:
        label("Contoh kalimat perbaikan")
        for d in R["sg"]:
            hit = f"model lalu membacanya sebagai {li}" if d["hit"] else f"model belum membacanya sebagai {li}"
            st.html(f'<div class="bl-sg"><div>{esc(d["text"])}</div><small>Ganti “{esc(d["old"])}” dengan “{esc(d["new"])}”: {hit}.</small></div>')
        st.caption("Hanya kata kerjanya yang diganti. Periksa apakah kalimatnya masih masuk akal dan sesuai dengan yang kamu ajarkan.")
    elif li and li != pred:
        st.caption("Belum ada kata kerja pengganti yang cocok untuk level itu.")
    if R["why"]:
        with st.expander(f"Mengapa model memilih {pred}?"):
            top = max(abs(v) for _, v, _ in R["why"])
            st.html(bars_html([(n, abs(v) / top, "#2E7D5B" if v > 0 else "#B4453A", strength(v, top)) for n, v, _ in R["why"]]))
            st.caption("Kata-kata yang paling memengaruhi tebakan. Ini menunjukkan cara model menghitung, bukan bukti bahwa tebakannya benar.")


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
    checks = [check(t, p) for t, p in zip(texts, P)]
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
    return df, out, pred, flag


def style_df(df):
    def lv(col):
        return [f"background-color:{WARNA[str(v).split()[0]]};color:{TEKS_DI_ATAS[str(v).split()[0]]}" for v in col]

    def kk(col):
        return ["background-color:rgba(214,150,40,.28)" if v == "Perlu dicek" else "" for v in col]
    return df.style.apply(lv, subset=["Level"]).apply(kk, subset=["Status"])


def render_batch(S):
    df, pred, flag = S["df"], S["pred"], S["flag"]
    n = len(pred)
    cnt = {l: pred.count(l) for l in LV}
    lo = cnt["L2"] + cnt["L3"]
    k = int(np.sum(flag))
    c1, c2, c3 = st.columns(3)
    c1.metric("Capaian dianalisis", n)
    c2.metric("Berpikir tingkat tinggi (L4–L6)", f"{n - lo} ({(n - lo) / n:.0%})")
    c3.metric("Perlu dicek manual", k)
    label("Sebaran level mata kuliah ini")
    st.html(bars_html([(f"{l} {NAMA[l]}", cnt[l] / n, WARNA[l], f"{cnt[l]} ({cnt[l] / n:.0%})") for l in LV]))
    lc = META.get("level_counts", {"L2": 319, "L3": 455, "L4": 35, "L5": 25, "L6": 76})
    base = (lc["L2"] + lc["L3"]) / sum(lc.values())
    st.caption(f"Sebagai pembanding, {base:.0%} contoh yang dipelajari model juga berada di L2–L3. Ini perkiraan model, bukan penilaian mutu mata kuliah.")
    label("Hasil per kalimat")
    only = st.toggle(f"Tampilkan hanya yang perlu dicek ({k})", key="only_flag", disabled=k == 0)
    view = df[flag] if only and k else df
    st.dataframe(style_df(view.drop(columns=["No"])), hide_index=True,
                 column_order=["Capaian pembelajaran", "Level", "Status"],
                 column_config={"Capaian pembelajaran": st.column_config.TextColumn(width="large")})
    st.caption(f"“Perlu dicek” berarti model ragu (margin di bawah {THR * 100:.0f} poin) atau kata kerjanya belum dikenal atau tidak ditemukan.")
    with st.expander("Baca teks lengkap dan alasannya"):
        st.html("".join(
            f'<div class="bl-sg"><div class="bl-num">{r["No"]}. {esc(r["Capaian pembelajaran"])}</div>'
            f'<small>{esc(r["Level"])} · {esc(r["Status"])}{" · " + esc(r["Alasan"]) if r["Alasan"] else ""}</small></div>'
            for _, r in view.iterrows()))
    if k:
        label("Periksa ulang satu baris")
        rows = df[flag].set_index("No")
        no = st.selectbox("Baris yang perlu dicek", list(rows.index), key="pick",
                          format_func=lambda i: f"Baris {i} · {rows.at[i, 'Level']}")
        st.html(f'<div class="bl-sg">{esc(rows.at[no, "Capaian pembelajaran"])}<br><small>{esc(rows.at[no, "Alasan"])}</small></div>')
        st.button("Periksa di tab pertama", key="btn_send", on_click=send_to_check,
                  args=(rows.at[no, "Capaian pembelajaran"],))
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

EX = {
    "Graf (Indonesia)": "Mahasiswa mampu menjelaskan konsep graf lanjut meliputi planaritas dan pewarnaan graf.",
    "Dua kata kerja": "Mahasiswa mampu secara kritis menganalisis penyebab kegagalan sistem dan mengevaluasi kinerja model.",
    "Aplikasi mobile": "Mahasiswa mampu merancang dan mengembangkan aplikasi mobile sederhana.",
    "Bahasa Inggris": "Students are able to evaluate the performance of classification models using RMSE.",
}

# ===== UI =====
st.html(CSS)
st.html(SCROLL_JS, unsafe_allow_javascript=True)
st.html('<div class="bl-head"><h1>BloomLens</h1><p>Seberapa dalam mahasiswa diminta berpikir? Dari memahami (L2) sampai mencipta (L6). '
        'Indonesia, Inggris, atau campuran.</p></div>')

with st.expander("Panduan uji cepat (1 menit)"):
    st.markdown(
        "1. **Periksa kalimat**: pilih contoh *Dua kata kerja*, lalu klik **Periksa**.\n"
        "2. **Audit mata kuliah**: klik **Isi dengan contoh daftar CPMK**, lalu **Analisis semua**.\n"
        "3. Di bawah tabel, pilih satu baris yang perlu dicek, lalu klik **Periksa di tab pertama**.\n"
        "4. **Model dan batasan**: lihat hasil uji dan level yang paling sering terlewat.")

tab1, tab2, tab3 = st.tabs(TABS, key="tabs", on_change="rerun")

# ------------------------------------------------------------ tab 1
with tab1:
    st.session_state.setdefault("txt", "")
    box = st.container()
    c1, c2 = st.columns(2)
    c2.selectbox("Atau coba contoh", [NO_EXAMPLE] + list(EX), key="contoh", on_change=pick_example,
                 help="Kalimat lengkapnya akan muncul di kotak di atas.")
    niat = c1.selectbox("Level yang kamu tuju (boleh kosong)", [NO_TARGET] + [f"{l} ({NAMA[l]})" for l in LV], key="niat",
                        help="Kalau diisi, kamu akan mendapat contoh kalimat perbaikan bila tebakannya berbeda.")
    text = " ".join(box.text_area("Capaian pembelajaran", key="txt", height=68,
                                  placeholder="Mahasiswa mampu menganalisis ...", max_chars=MAX_CHARS).split())
    if st.button("Periksa", type="primary", key="btn1"):
        if len(text.split()) < 3:
            st.warning("Tulis minimal satu kalimat capaian pembelajaran (3 kata atau lebih).")
            st.session_state.pop("checked", None)
        else:
            st.session_state.checked = text
    # Hasil disimpan, jadi tidak hilang saat rerun; hilang hanya bila kalimatnya diubah.
    if text and st.session_state.get("checked") == text:
        render_one(analyze(text, niat))

# ------------------------------------------------------------ tab 2
with tab2:
    st.write("Tempel daftar capaian pembelajaran **satu mata kuliah** (satu kalimat per baris) atau unggah file `.txt` / `.csv`. "
             f"Maksimal {MAX_ROWS} kalimat. Hasilnya berupa tabel, sebaran level, dan file CSV yang bisa diunduh.")
    if "batch_txt" not in st.session_state:
        st.session_state.batch_txt = ""
    st.button("Isi dengan contoh daftar CPMK", key="btn_sample", on_click=lambda: st.session_state.update(batch_txt=SAMPLE))
    btxt = st.text_area("Daftar capaian pembelajaran", key="batch_txt", height=200,
                        placeholder="Satu capaian pembelajaran per baris...")
    up = st.file_uploader(f"…atau unggah file (.txt atau .csv, maksimal {MAX_FILE_MB} MB)", type=["txt", "csv"], key="batch_file",
                          max_upload_size=MAX_FILE_MB)
    strip = st.checkbox("Buang nomor / label awalan (mis. “1.” atau “CPMK-1:”)", value=True, key="batch_strip")

    lines, col_note = None, None
    if up is not None:
        if up.size > MAX_FILE:
            st.error(f"File terlalu besar (maksimal {MAX_FILE_MB} MB).")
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
            st.session_state.pop("pick", None)
            st.session_state["batch_res"] = dict(df=df, csv=out, pred=pred, flag=flag, short=short, trunc=trunc, over=over)
    if st.session_state.get("batch_res"):
        render_batch(st.session_state["batch_res"])

# ------------------------------------------------------------ tab 3
with tab3:
    ntr = META.get("n_train", 910)
    lc = META.get("level_counts", {"L2": 319, "L3": 455, "L4": 35, "L5": 25, "L6": 76})
    st.markdown("#### Apa yang dilakukan alat ini?")
    st.write(f"BloomLens belajar dari **{ntr} capaian pembelajaran** dari 19 institusi, lalu menebak level kalimat baru "
             "dari kata kerja dan kata-kata di sekitarnya. Cakupannya L2–L6 dan hanya capaian pembelajaran, bukan soal ujian.")
    st.markdown("#### Seberapa bisa dipercaya?")
    st.write("Saat diuji pada kalimat yang tidak dipakai untuk belajar: tebakan yang **yakin** benar sekitar **9 dari 10** kali, "
             "sedangkan yang **ragu** hanya sekitar **6 dari 10** kali.")
    st.markdown("#### Level mana yang paling sering terlewat?")
    st.write("Dari semua kalimat pada tiap level, inilah bagian yang berhasil dikenali model:")
    found = {"L2": 0.85, "L3": 0.85, "L4": 0.51, "L5": 0.81, "L6": 0.81}
    st.html(bars_html([(f"{l} {NAMA[l]}", found[l], WARNA[l], f"{found[l]:.0%}") for l in LV]))
    st.write("**Menganalisis (L4) paling sulit**: hanya sekitar separuhnya yang dikenali, terutama pada kalimat berbahasa Inggris.")
    st.markdown("#### Yang perlu diingat")
    st.markdown(
        "- Contoh yang dipelajari model diberi label oleh pembuat dataset, belum diperiksa ulang oleh pakar kurikulum.\n"
        "- Model mengenali pola kata. Ia tidak benar-benar memahami isi kalimat.\n"
        "- Contoh kalimat perbaikan dinilai oleh model yang sama, jadi tetap perlu kamu periksa.\n"
        "- Di kampus atau bidang lain, hasilnya bisa lebih lemah.")
    with st.expander("Angka lengkap untuk penilai teknis"):
        st.write("Model: TF-IDF + fitur kata kerja tertinggi + Logistic Regression. Ukuran: macro-F1 (makin dekat 1 makin baik).")
        st.table(pd.DataFrame({
            "Cara menguji": ["Acak, 5-fold × 5 ulangan", "Institusi yang belum pernah dilihat"],
            "Baseline TF-IDF + LR": ["0,659 ± 0,014", "0,580"],
            "Model ini": ["0,743 ± 0,010", "0,714"],
            "Hanya kata kerja utama": ["0,719 ± 0,002", "0,726"],
        }).set_index("Cara menguji"))
        st.table(pd.DataFrame({
            "Level": [f"{l} {NAMA[l]}" for l in LV],
            "Precision": ["0,89", "0,87", "0,53", "0,69", "0,65"],
            "Recall": ["0,85", "0,85", "0,51", "0,81", "0,81"],
            "F1": ["0,87", "0,86", "0,52", "0,75", "0,72"],
            "Jumlah contoh": [str(lc.get(l, "?")) for l in LV],
        }).set_index("Level"))
        st.table(pd.DataFrame({
            "Bahasa": ["Indonesia", "Campuran", "Inggris"],
            "Jumlah kalimat": ["462", "246", "202"],
            "macro-F1": ["0,75", "0,74", "0,68"],
            "F1 L4": ["0,65", "0,52", "0,11 (7 contoh)"],
        }).set_index("Bahasa"))
        st.write(f"Ditandai ragu bila margin (selisih dua peluang teratas) di bawah {THR * 100:.0f} poin persen. Hasil juga ditandai perlu dicek bila ada "
                 "kata kerja yang belum dikenal atau tidak ditemukan; aturan kata kerja ini belum dievaluasi terpisah.")
    with st.expander("Detail teknis"):
        ver_m = META.get("sklearn_version", "tidak tercatat")
        st.write(f"Model dilatih dengan scikit-learn **{ver_m}**, aplikasi ini berjalan dengan **{sklearn.__version__}**. "
                 f"Waktu latih: {META.get('trained_at', 'tidak tercatat')}. Checksum data (md5): {META.get('data_md5', 'tidak tercatat')}.")
        if str(ver_m).split(".")[:2] != sklearn.__version__.split(".")[:2] and ver_m != "tidak tercatat":
            st.warning("Versi scikit-learn model dan aplikasi berbeda. Hasil bisa tidak akurat atau error. "
                       "Samakan versi di requirements.txt dengan versi latih model.")
