"""bl.py - logika kata kerja BloomLens AI (dipakai saat pelatihan DAN saat demo).

Semua fitur diambil dari TEKS kalimat. Tidak ada kolom anotasi yang dipakai.
"""
import re
from collections import Counter, defaultdict
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

LV = ['L2', 'L3', 'L4', 'L5', 'L6']
RANK = {l: i for i, l in enumerate(LV)}          # urutan level eksplisit

MODAL = {'mampu', 'dapat', 'can', 'able', 'capable'}
CONJ = {'dan', 'and', 'serta', 'atau', 'or', ','}
# kata pengisi yang boleh berada di antara "mampu/dapat" dan kata kerja utama
SKIP = {'untuk', 'to', 'of', 'be', 'able', 'mampu', 'dapat', 'mau', 'akan', 'harus', 'juga',
        'lebih', 'sangat', 'dengan', 'properly', 'effectively', 'efficiently', 'independently',
        'critically', 'correctly', 'systematically', 'mandiri', 'sistematis', 'kritis',
        'efektif', 'efisien', 'tepat', 'benar', 'baik', 'cepat', 'terampil', 'mahir'}
SUBJECT = {'mahasiswa', 'mahasiswi', 'peserta', 'students', 'student', 'participants',
           'participant', 'lulusan', 'course', 'the'}
ME_NOUN = {'metode', 'metodologi', 'mesin', 'media', 'memori', 'mekanisme', 'mekatronika',
           'mekanika', 'menu', 'meter', 'mental', 'medis', 'mengenai', 'menengah',
           'berbagai', 'bermacam', 'berdasarkan', 'berbasis', 'berupa', 'bertujuan',
           'berkaitan', 'terhadap', 'terkait'}
_PREFIX = re.compile(r'^(memper|mem|meng|meny|men|me|ber|ter)[a-z\-]{3,}$')


def verb_like(tok, known=None):
    """Apakah token terlihat seperti kata kerja? (awalan Indonesia, atau dikenal dari data latih)"""
    if known and tok in known:
        return True
    return bool(_PREFIX.match(tok)) and tok not in ME_NOUN


def _skip_fillers(toks, i):
    """Lewati kata pengisi/kata keterangan mulai dari indeks i. 'secara X' dilewati dua kata."""
    n = len(toks)
    while i < n:
        if toks[i] == 'secara':
            i += 2
        elif toks[i] in SKIP:
            i += 1
        else:
            break
    return i


def parse(text, known=None):
    """Kembalikan (daftar_kata_kerja, token_konteks).

    daftar_kata_kerja[0] = kata kerja utama; sisanya kata kerja majemuk
    (setelah dan/serta/atau/koma, hanya jika terlihat seperti kata kerja).
    token_konteks = token setelah kata kerja utama (tanpa tanda koma).
    """
    toks = re.findall(r"[a-zA-Z\-]+|,", text.lower())
    start = 0
    for i, tk in enumerate(toks):
        if tk in MODAL:
            start = i + 1
            break
    else:                                      # tidak ada "mampu/dapat": lewati subjek di awal
        while start < len(toks) and toks[start] in SUBJECT:
            start += 1
    i0 = _skip_fillers(toks, start)
    if i0 >= len(toks) or toks[i0] == ',':
        return [], [t for t in toks if t != ',']
    verbs = [toks[i0]]
    j = i0 + 1
    limit = min(len(toks), i0 + 12)
    while j < limit:
        if toks[j] in CONJ:
            k = _skip_fillers(toks, j + 1)
            if k < len(toks) and verb_like(toks[k], known):
                verbs.append(toks[k])
                j = k
        j += 1
    rest = [t for t in toks[i0 + 1:] if t != ',']
    return verbs, rest


def verbs_of(text, known=None):
    return parse(text, known)[0]


class VerbMax(BaseEstimator, TransformerMixin):
    """Fitur 'kata kerja tertinggi'.

    Tiap kata kerja dipetakan ke level dominannya (dipelajari HANYA dari data latih,
    dari kalimat berkata kerja tunggal), lalu diambil level tertinggi di kalimat.
    Kata kerja yang jarang (< min_support) atau tak dikenal -> 'fallback' (kolom terakhir).
    """

    def __init__(self, min_support=2):
        self.min_support = min_support

    def fit(self, X, y):
        first = Counter()
        for t in X:
            v = parse(t)[0]
            if v:
                first[v[0]] += 1
        self.known_ = {w for w, n in first.items() if n >= 2}
        c = defaultdict(Counter)
        for t, l in zip(X, y):
            v = parse(t, self.known_)[0]
            if len(v) == 1:
                c[v[0]][l] += 1
        self.map_ = {k: max(cn, key=cn.get) for k, cn in c.items()
                     if sum(cn.values()) >= self.min_support}
        self.counts_ = {k: dict(cn) for k, cn in c.items()}   # untuk fitur saran di demo
        return self

    def transform(self, X):
        M = np.zeros((len(X), len(LV) + 1))
        nofb = 0
        for i, t in enumerate(X):
            ls = [self.map_[v] for v in parse(t, self.known_)[0] if v in self.map_]
            if ls:
                M[i, RANK[max(ls, key=RANK.get)]] = 1      # urutan level eksplisit, bukan string
            else:
                M[i, -1] = 1
                nofb += 1
        self.fallback_rate_ = nofb / max(len(X), 1)
        return sparse.csr_matrix(M)

    def explain(self, text):
        """Untuk demo: kata kerja yang terbaca dan level pemetaannya."""
        v = parse(text, self.known_)[0]
        return [(w, self.map_.get(w)) for w in v]


# ---------------------------------------------------------------------------
# Saran penulisan ulang (hanya mengganti KATA KERJA; objek kalimat tidak diubah)
# ---------------------------------------------------------------------------
_ID_MARK = {'mampu', 'dapat', 'mahasiswa', 'dan', 'yang', 'untuk', 'dengan', 'serta', 'atau', 'dalam', 'pada'}


def _is_indonesian(text):
    toks = set(re.findall(r"[a-zA-Z\-]+", text.lower()))
    return bool(toks & _ID_MARK)


_EN_ME = {'measure', 'memorize', 'mention', 'merge', 'meet', 'mesh', 'mediate', 'memorise', 'bear', 'bernoulli'}


def _verb_is_indonesian(v):
    return bool(_PREFIX.match(v)) and v not in _EN_ME


def _swap_verb(text, old, new):
    """Ganti kemunculan pertama kata `old` (utuh) dengan `new`, jaga huruf kapital."""
    m = re.search(r"\b" + re.escape(old) + r"\b", text, flags=re.I)
    if not m:
        return None
    rep = new.capitalize() if m.group(0)[:1].isupper() else new
    return text[:m.start()] + rep + text[m.end():]


def suggest(text, target, vm, predict_fn, k=3, min_support=3, min_purity=0.6):
    """Usulkan kata kerja pengganti agar kalimat terbaca di level `target`.

    predict_fn(teks) -> (level_tebakan, probabilitas_level_target).
    Kandidat = kata kerja yang di data latih dominan di level target (murni >= min_purity,
    muncul >= min_support kali sebagai kata kerja tunggal), berbahasa sama dengan kalimat.
    Setiap usulan DIUJI ulang dengan model; hasil yang membuat model menebak `target`
    ditaruh di depan. Mengembalikan daftar dict.
    """
    verbs = parse(text, vm.known_)[0]
    if not verbs:
        return []
    mp = vm.map_
    mapped = [(v, mp[v]) for v in verbs if v in mp]
    if mapped:
        top = max(RANK[l] for _, l in mapped)
        old = next(v for v, l in mapped if RANK[l] == top)    # kata kerja yang "mendorong" tebakan
    else:
        old = verbs[0]
    idn = _is_indonesian(text)
    cands = []
    for v, cn in vm.counts_.items():
        n = sum(cn.values())
        if v == old or n < min_support or cn.get(target, 0) / n < min_purity:
            continue
        if _verb_is_indonesian(v) != idn:                     # bahasa kandidat = bahasa kalimat
            continue
        cands.append((cn.get(target, 0) / n, n, v))
    cands.sort(reverse=True)
    out = []
    for pur, n, v in cands[:12]:
        new_text = _swap_verb(text, old, v)
        if new_text is None:
            continue
        lvl, p = predict_fn(new_text)
        out.append({'old': old, 'new': v, 'text': new_text, 'hit': lvl == target, 'prob': float(p),
                    'support': n, 'purity': pur})
    out.sort(key=lambda d: (not d['hit'], -d['prob']))
    return out[:k]
