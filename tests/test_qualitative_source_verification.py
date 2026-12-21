from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "paper_artifacts"
    / "qualitative_reproducibility"
    / "scripts"
    / "generate_qualitative_figures.py"
)


def _load_module():
    specification = importlib.util.spec_from_file_location(
        "generate_qualitative_figures_test",
        SCRIPT,
    )
    assert specification is not None
    assert specification.loader is not None

    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)

    return module


def _raw_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _normalized_sha256(payload: bytes) -> str:
    normalized = payload.replace(b"\r\n", b"\n")
    normalized = normalized.replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def test_verify_sources_accepts_lf_and_crlf_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()

    archival_script = tmp_path / "archival.py"
    npz = tmp_path / "selected.npz"
    validation = tmp_path / "validation.csv"
    metadata = tmp_path / "metadata.json"

    archival_payload = b"print('archival')\n"
    npz_payload = b"trusted-binary-npz\x00\x01"
    validation_lf = b"metric,value\nrmse,1.0\n"
    metadata_lf = b'{\n  "case": "example"\n}\n'

    archival_script.write_bytes(archival_payload)
    npz.write_bytes(npz_payload)
    validation.write_bytes(validation_lf)
    metadata.write_bytes(metadata_lf)

    source_files = {
        "plot_qualitative_final_v4_original.py": archival_script,
        "selected_task3_cases.npz": npz,
        "selected_case_validation.csv": validation,
        "selected_case_metadata.json": metadata,
    }

    expected = {
        "plot_qualitative_final_v4_original.py": _raw_sha256(
            archival_payload
        ),
        "selected_task3_cases.npz": _raw_sha256(npz_payload),
        "selected_case_validation.csv": _normalized_sha256(
            validation_lf
        ),
        "selected_case_metadata.json": _normalized_sha256(
            metadata_lf
        ),
    }

    monkeypatch.setattr(module, "SOURCE_FILES", source_files)
    monkeypatch.setattr(module, "EXPECTED_SHA256", expected)

    # Canonical LF checkout.
    module.verify_sources()

    # Equivalent Windows CRLF checkout.
    validation.write_bytes(
        validation_lf.replace(b"\n", b"\r\n")
    )
    metadata.write_bytes(
        metadata_lf.replace(b"\n", b"\r\n")
    )

    module.verify_sources()

    assert module.sha256(validation) != expected[
        "selected_case_validation.csv"
    ]
    assert module.sha256_normalized_text(validation) == expected[
        "selected_case_validation.csv"
    ]


def test_verify_sources_keeps_binary_hash_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()

    archival_script = tmp_path / "archival.py"
    npz = tmp_path / "selected.npz"
    validation = tmp_path / "validation.csv"
    metadata = tmp_path / "metadata.json"

    archival_payload = b"print('archival')\n"
    npz_payload = b"trusted-binary-npz\x00\x01"
    validation_payload = b"metric,value\nrmse,1.0\n"
    metadata_payload = b'{"case": "example"}\n'

    archival_script.write_bytes(archival_payload)
    npz.write_bytes(npz_payload)
    validation.write_bytes(validation_payload)
    metadata.write_bytes(metadata_payload)

    monkeypatch.setattr(
        module,
        "SOURCE_FILES",
        {
            "plot_qualitative_final_v4_original.py":
                archival_script,
            "selected_task3_cases.npz": npz,
            "selected_case_validation.csv": validation,
            "selected_case_metadata.json": metadata,
        },
    )

    monkeypatch.setattr(
        module,
        "EXPECTED_SHA256",
        {
            "plot_qualitative_final_v4_original.py":
                _raw_sha256(archival_payload),
            "selected_task3_cases.npz":
                _raw_sha256(npz_payload),
            "selected_case_validation.csv":
                _normalized_sha256(validation_payload),
            "selected_case_metadata.json":
                _normalized_sha256(metadata_payload),
        },
    )

    module.verify_sources()

    npz.write_bytes(npz_payload + b"changed")

    with pytest.raises(
        RuntimeError,
        match="Unexpected SHA-256",
    ):
        module.verify_sources()
