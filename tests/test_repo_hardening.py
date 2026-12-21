"""Checks on the documentation, line endings and the preflight scripts."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_gitattributes_enforces_lf_sh():
    ga = ROOT / ".gitattributes"
    assert ga.exists()
    assert "*.sh text eol=lf" in ga.read_text(encoding="utf-8")


def test_preflight_scripts_exist():
    assert (ROOT / "scripts" / "preflight_final_task1_seed11.ps1").exists()
    assert (ROOT / "scripts" / "preflight_final_task1_seed11.sh").exists()


def test_preflight_scripts_generate_split():
    for name in ("preflight_final_task1_seed11.ps1", "preflight_final_task1_seed11.sh"):
        blob = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "make_internal_split.py" in blob
        assert "split refreshed" in blob.lower()


def test_smoke_pipeline_is_lf():
    raw = (ROOT / "scripts" / "run_smoke_pipeline.sh").read_bytes()
    assert b"\r\n" not in raw


def test_docs_mention_seed11_preflight():
    blob = _read("docs/RUN_COMMANDS.md") + _read("README.md")
    assert "preflight_final_task1_seed11" in blob
    assert "config_icassp2025_task1_final_sparse_seed11.yaml" in blob


def test_external_not_called_dense_map_transfer():
    ext = _read("docs/external_3p5ghz_validation.md").lower()
    assert "not a dense radio-map" in ext
    assert "dense radio-map transfer" not in ext


def test_material_proxy_wording():
    blob = (_read("README.md") + _read("docs/preprocessing_icassp2025.md")).lower()
    assert "material prox" in blob  # material proxy / material proxies


def test_fewshot_keys_have_no_nan():
    src = _read("scripts/analysis/evaluate_external_3p5ghz.py")
    assert '{m}|{fr}|{ct}' not in src  # old ugly key removed
    assert "frac{float(fr):g}" in src and "count{int(ct)}" in src
