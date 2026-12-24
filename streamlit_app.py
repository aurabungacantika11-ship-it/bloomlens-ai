import html, re
import joblib, numpy as np, streamlit as st
from scipy import sparse
from bl import VerbMax, suggest, LV as LV_EXPECTED  # noqa: F401  (VerbMax diperlukan agar model bisa dimuat)

st.set_page_config(page_title="BloomLens AI", page_icon="🔍", layout="centered")
NAMA = {"L2": "Memahami", "L3": "Menerapkan", "L4": "Menganalisis", "L5": "Mengevaluasi", "L6": "Mencipta"}
MAX_CHARS = 600


@st.cache_resource
def load():
    M = joblib.load("bloomlens_model.joblib")
    vec, vm, clf = M["vec"], M["vm"], M["clf"]
    LV = list(clf.classes_)
    assert LV == LV_EXPECTED, f"Urutan kelas model {LV} tidak sama dengan urutan Bloom {LV_EXPECTED}"
    uni = {w: i for i, w in enumerate(vec.get_feature_names_out()) if " " not in w}
    return M, vec, vm, clf, LV, uni


M, vec, vm, clf, LV, UNI = load()
THR, AF, AC = M["margin_thr"], M.get("acc_flag"), M.get("acc_conf")
pct = lambda x: f"±{x:.0%}" if x is not None else "(tidak tersedia)"


def feats(t):
    return sparse.hstack([vec.transform([t]), vm.transform([t])]).tocsr()


def analyze(text, niat):
    x = feats(text)
    p = clf.predict_proba(x)[0]
    order = np.argsort(-p)
    pred, margin = LV[order[0]], p[order[0]] - p[order[1]]
    coef = clf.coef_[order[0]]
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
                q = clf.predict_proba(feats(t))[0]
                return LV[int(np.argmax(q))], q[LV.index(li)]
            sg = suggest(text, li, vm, pf, k=3)
    return p, pred, margin, spans, vm.explain(text), sg


def highlight_html(spans):
    out = []
    for tok, sc in spans:
        t = html.escape(tok)
        if abs(sc) > 0.05:
            a = min(abs(sc) / 2.0, 0.6)
            col = f"rgba(46,160,67,{a:.2f})" if sc > 0 else f"rgba(220,60,60,{a:.2f})"
            out.append(f'<span style="background:{col};border-radius:3px;padding:0 1px">{t}</span>')
        else:
            out.append(t)
    return "".join(out)


st.title("🔍 BloomLens AI")
st.caption("Tempel satu **capaian pembelajaran** mata kuliah (Indonesia / Inggris / campuran). BloomLens menebak level taksonomi Bloom-nya (L2-L6), "
           "menunjukkan kata yang memengaruhi tebakan, dan memberi tahu kapan model ragu. "
           "Ruang lingkup: hanya capaian pembelajaran (bukan soal ujian), hanya L2-L6. Alat bantu, bukan pengganti validasi pakar kurikulum.")

EX = ["Mahasiswa mampu menjelaskan konsep graf lanjut meliputi planaritas dan pewarnaan graf.",
      "Mahasiswa mampu secara kritis menganalisis penyebab kegagalan sistem dan mengevaluasi kinerja model.",
      "Mahasiswa mampu merancang dan mengembangkan aplikasi mobile sederhana.",
      "Students are able to evaluate the performance of classification models using RMSE."]
if "txt" not in st.session_state:
    st.session_state.txt = ""
ex = st.selectbox("Contoh kalimat (opsional)", ["(tulis sendiri)"] + EX)
if ex != "(tulis sendiri)" and st.session_state.get("last_ex") != ex:
    st.session_state.txt = ex
st.session_state.last_ex = ex
text = st.text_area("Capaian pembelajaran", key="txt", height=110, placeholder="Mahasiswa mampu menganalisis ...", max_chars=MAX_CHARS)
niat = st.selectbox("Level yang kamu maksud (opsional)", ["(tidak diisi)"] + [f"{l} ({NAMA[l]})" for l in LV])

if st.button("Analisis", type="primary"):
    text = text.strip()
    if len(text.split()) < 3:
        st.warning("Tulis minimal satu kalimat capaian pembelajaran.")
    else:
        p, pred, margin, spans, verbs, sg = analyze(text, niat)
        st.subheader(f"Tebakan: {pred} - {NAMA[pred]}")
        st.bar_chart({f"{l} {NAMA[l]}": float(p[i]) for i, l in enumerate(LV)}, horizontal=True)
        if verbs:
            st.markdown("🔎 **Kata kerja terbaca:** " + ", ".join(
                f"*{w}* → {NAMA[l]} ({l})" if l else f"*{w}* → belum dikenal" for w, l in verbs))
        if margin < THR:
            st.warning(f"⚠️ **Model ragu** (selisih dua level teratas hanya {margin:.2f}). Pada validasi, tebakan seperti ini hanya benar {pct(AF)}, jadi sebaiknya dicek manual.")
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
                        st.markdown(f"- **{d['old']} → {d['new']}**: “{d['text']}” ({hit}) · di data latih dipakai pada {d['support']} kalimat, {d['purity']:.0%} berlevel {li}")
        st.markdown("**Kontribusi kata tunggal terhadap tebakan** (hijau mendorong tebakan, merah menolak; linear, bukan penjelasan penuh model):")
        st.markdown(highlight_html(spans), unsafe_allow_html=True)
