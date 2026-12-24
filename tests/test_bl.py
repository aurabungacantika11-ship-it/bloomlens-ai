"""Pembacaan kata kerja (bl.py)."""
from bl import parse


def kata(kalimat):
    return parse(kalimat)[0]


def test_kata_keterangan_dilewati():
    assert kata("Mahasiswa mampu secara kritis menganalisis data.")[0] == "menganalisis"


def test_dua_kata_kerja_terbaca():
    assert kata("Mahasiswa mampu menjelaskan dan mengevaluasi hasil.") == ["menjelaskan", "mengevaluasi"]


def test_kata_kerja_kedua_bahasa_inggris_perlu_daftar_kata():
    # Model memanggil parse dengan daftar kata kerja yang dikenalnya.
    kalimat = "Students are able to explain and evaluate the results."
    assert parse(kalimat, known={"explain", "evaluate"})[0] == ["explain", "evaluate"]
