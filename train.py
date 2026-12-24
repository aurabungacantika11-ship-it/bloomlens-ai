"""Latih ulang dan uji BloomLens dari korpus mentah.

    python train.py path/ke/indobloom_ai_corpus.csv

Korpus tidak disertakan di repo. Hasil ditulis ke folder hasil/ (model baru tidak menimpa model aplikasi).
Logika sama dengan notebook proyek: dedup -> CV 5-fold x 5 seed -> uji per institusi -> model akhir.
"""
import datetime, hashlib, json, pathlib, re, sys, warnings

import joblib, numpy as np, pandas as pd, sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer

from bl import LV, VerbMax, parse

# scikit-learn 1.6.1 dengan scipy baru memunculkan peringatan "iprint" yang tidak memengaruhi hasil.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
SEEDS = range(5)


def muat(path):
    """Baca korpus. Kalimat kembar berlabel beda dibuang semua; kembar murni disisakan satu."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["text"] = df.outcome_text.str.strip()
    df["key"] = df.text.map(lambda s: re.sub(r"\W+", " ", s.lower()).strip())
    n_label = df.groupby("key").bloom_level.nunique()
    df = df[~df.key.isin(n_label[n_label > 1].index)]
    return df.drop_duplicates("key").reset_index(drop=True)


def tfidf(**k):
    return TfidfVectorizer(sublinear_tf=True, **k)


def lr(cw=None):
    return LogisticRegression(C=10, max_iter=3000, class_weight=cw)


def kata_kerja_utama(arr):
    return ["V_" + (parse(t)[0][0] if parse(t)[0] else "NONE") for t in arr]


MODEL = {
    "A: baseline TF-IDF + LR": lambda: make_pipeline(tfidf(ngram_range=(1, 2)), lr()),
    "B: + class weight": lambda: make_pipeline(tfidf(ngram_range=(1, 2)), lr("balanced")),
    "D: kata kerja utama saja": lambda: make_pipeline(
        FunctionTransformer(kata_kerja_utama, validate=False), tfidf(token_pattern=r"\S+"), lr("balanced")),
    "H: model aplikasi": lambda: make_pipeline(make_union(tfidf(ngram_range=(1, 2)), VerbMax()), lr("balanced")),
}


def validasi_silang(buat, X, y):
    """Kembalikan prediksi per seed dan rata-rata peluang antar seed."""
    preds, P = [], np.zeros((len(y), len(LV)))
    for seed in SEEDS:
        p = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            m = buat().fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
            P[te] += m.predict_proba(X[te])
        preds.append(p)
    return preds, P / len(SEEDS)


def per_institusi(buat, X, y, inst):
    """Leave-one-institution-out: tiap institusi bergantian jadi data uji."""
    p = np.empty(len(y), dtype=object)
    for nama in np.unique(inst):
        te = inst == nama
        p[te] = buat().fit(X[~te], y[~te]).predict(X[te])
    return f1_score(y, p, average="macro")


def main(path):
    out = pathlib.Path("hasil")
    out.mkdir(exist_ok=True)
    md5 = hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()
    df = muat(path)
    X, y, inst = df.text.values, df.bloom_level.values, df.institution_code.values

    baris, simpan = [], {}
    for nama, buat in MODEL.items():
        preds, P = validasi_silang(buat, X, y)
        f = [f1_score(y, p, average="macro") for p in preds]
        baris.append({"model": nama, "cv_macro_f1": np.mean(f), "cv_std": np.std(f, ddof=1),
                      "institusi_baru_macro_f1": per_institusi(buat, X, y, inst)})
        simpan[nama] = preds, P
    preds, P = simpan["H: model aplikasi"]
    ringkas = pd.DataFrame(baris).set_index("model").round(3)

    prf = np.mean([precision_recall_fscore_support(y, p, labels=LV, zero_division=0)[:3] for p in preds], axis=0)
    level = pd.DataFrame(prf.T, index=LV, columns=["precision", "recall", "f1"]).round(2)
    level["jumlah"] = [int((y == l).sum()) for l in LV]
    bingung = pd.DataFrame(sum(confusion_matrix(y, p, labels=LV) for p in preds) / len(preds), index=LV, columns=LV).round(1)

    # Ambang "ragu": 25% prediksi dengan margin terkecil. Akurasinya diukur silang antar dua paruh data.
    urut = np.sort(P, 1)
    margin = urut[:, -1] - urut[:, -2]
    benar = np.array(LV)[P.argmax(1)] == y
    ambang = float(np.percentile(margin, 25))
    idx = np.random.RandomState(0).permutation(len(y))
    a, b = idx[: len(y) // 2], idx[len(y) // 2:]
    ragu = np.zeros(len(y), bool)
    ragu[b] = margin[b] < np.percentile(margin[a], 25)
    ragu[a] = margin[a] < np.percentile(margin[b], 25)

    vec = tfidf(ngram_range=(1, 2)).fit(X)
    vm = VerbMax().fit(X, y)
    clf = lr("balanced").fit(sparse.hstack([vec.transform(X), vm.transform(X)]).tocsr(), y)
    meta = {"sklearn_version": sklearn.__version__, "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "n_train": len(df), "level_counts": {l: int((y == l).sum()) for l in LV}, "data_md5": md5,
            "cv_macroF1_H_mean": float(ringkas.loc["H: model aplikasi", "cv_macro_f1"])}
    joblib.dump({"vec": vec, "vm": vm, "clf": clf, "margin_thr": ambang, "acc_flag": float(benar[ragu].mean()),
                 "acc_conf": float(benar[~ragu].mean()), "meta": meta}, out / "bloomlens_model.joblib")

    ringkas.to_csv(out / "perbandingan_model.csv")
    level.to_csv(out / "per_level.csv")
    bingung.to_csv(out / "matriks_kebingungan.csv")
    print(json.dumps(meta, indent=2))
    for judul, t in (("Perbandingan model", ringkas), ("Per level (model aplikasi)", level),
                     ("Matriks kebingungan, rata-rata 5 seed (baris = label)", bingung)):
        print(f"\n{judul}\n{t}")
    print(f"\nAmbang ragu {ambang:.3f} | yakin benar {benar[~ragu].mean():.1%} | ragu benar {benar[ragu].mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
