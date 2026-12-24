"""Alur utama aplikasi, dijalankan tanpa browser."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import AKAR


@pytest.fixture
def app(monkeypatch):
    monkeypatch.chdir(AKAR)
    at = AppTest.from_file(str(AKAR / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def html(at):
    return " ".join(str(e.proto.body) for e in at.get("html"))


def test_periksa_satu_kalimat(app):
    app.selectbox(key="contoh").set_value("Dua kata kerja").run()
    app.button(key="btn1").click().run()
    assert "L5 · Mengevaluasi" in html(app)


def test_masukan_berisi_kode_tidak_dijalankan(app):
    app.text_area(key="txt").set_value("<script>alert(1)</script> dan menjelaskan konsep").run()
    app.button(key="btn1").click().run()
    assert not app.exception
    assert "<script>alert" not in html(app)


def test_audit_lalu_periksa_ulang(app):
    app.button(key="btn_sample").click().run()
    app.button(key="btn_batch").click().run()
    assert [m.value for m in app.metric] == ["7", "3 (43%)", "2"]
    app.button(key="btn_send").click().run()
    assert app.session_state["tabs"] == "Periksa kalimat"
    assert app.text_area(key="txt").value
