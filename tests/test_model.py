"""Model yang disimpan bisa dimuat dan masih berperilaku seperti saat diuji."""
import joblib
import pytest
from scipy import sparse

from conftest import AKAR
from bl import LV, VerbMax  # noqa: F401  (VerbMax diperlukan untuk memuat model)


@pytest.fixture(scope="module")
def M():
    return joblib.load(AKAR / "bloomlens_model.joblib")


def tebak(M, kalimat):
    x = sparse.hstack([M["vec"].transform([kalimat]), M["vm"].transform([kalimat])]).tocsr()
    return M["clf"].classes_[M["clf"].predict_proba(x)[0].argmax()]


def test_urutan_kelas(M):
    assert list(M["clf"].classes_) == LV


@pytest.mark.parametrize("kalimat, level", [
    ("Mahasiswa mampu menjelaskan konsep dasar basis data relasional.", "L2"),
    ("Mahasiswa mampu secara kritis menganalisis penyebab kegagalan sistem dan mengevaluasi kinerja model.", "L5"),
])
def test_contoh_tetap(M, kalimat, level):
    assert tebak(M, kalimat) == level


def test_data_latih_tercatat(M):
    assert M["meta"]["n_train"] == 910
    assert M["meta"]["data_md5"] == "8e13dc3e5bdfac01d1c4e5f06806ff14"
