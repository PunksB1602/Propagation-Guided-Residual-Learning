"""Portable generator for the final WallPath-PI qualitative figures.

This wrapper loads the exact archived final-v4 plotting implementation,
replaces its original machine-specific paths with repository-relative paths,
and writes outputs only to an explicitly supplied directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
DATA_DIR = PACKAGE_ROOT / "data"

ARCHIVAL_SCRIPT = (
    SCRIPT_DIR / "plot_qualitative_final_v4_original.py"
)

SOURCE_FILES = {
    "plot_qualitative_final_v4_original.py": ARCHIVAL_SCRIPT,
    "selected_task3_cases.npz": (
        DATA_DIR / "selected_task3_cases.npz"
    ),
    "selected_case_validation.csv": (
        DATA_DIR / "selected_case_validation.csv"
    ),
    "selected_case_metadata.json": (
        DATA_DIR / "selected_case_metadata.json"
    ),
}

EXPECTED_SHA256 = {
    "plot_qualitative_final_v4_original.py": (
        "d6a628880de12d5b134380b82456ea9b"
        "f7728c0c4faed188408075677d6ba70a"
    ),
    "selected_task3_cases.npz": (
        "1cde27e5cbbd24de2f13ece3c451dd41"
        "ebaf03db470b3f8399b432e80af158bf"
    ),
    "selected_case_validation.csv": (
        "a3e5f31082f32e3c08e61be648aa3488"
        "1ac72e74a9bfeb073c8584a8ccb0c54e"
    ),
    "selected_case_metadata.json": (
        "25636bd1f2ce44fc08d52603dcfae827"
        "b3eff059a39928e0abd5cbd61561d80f"
    ),
}

NORMALIZED_TEXT_SOURCES = frozenset(
    {
        "selected_case_validation.csv",
        "selected_case_metadata.json",
    }
)

EXPECTED_OUTPUTS = (
    "task3_b23_predictions_v4.png",
    "task3_b23_predictions_v4.pdf",
    "task3_b23_errors_v4.png",
    "task3_b23_errors_v4.pdf",
    "supp_source_like_predictions_v4.png",
    "supp_source_like_predictions_v4.pdf",
    "supp_source_like_errors_v4.png",
    "supp_source_like_errors_v4.pdf",
    "supp_frequency_shift_predictions_v4.png",
    "supp_frequency_shift_predictions_v4.pdf",
    "supp_frequency_shift_errors_v4.png",
    "supp_frequency_shift_errors_v4.pdf",
    "supp_additional_antenna_predictions_v4.png",
    "supp_additional_antenna_predictions_v4.pdf",
    "supp_additional_antenna_errors_v4.png",
    "supp_additional_antenna_errors_v4.pdf",
    "figure_manifest_v4.json",
)


def sha256(path: Path) -> str:
    """Return the raw-byte SHA-256 of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def sha256_normalized_text(path: Path) -> str:
    """Hash text after canonical CRLF/CR-to-LF normalization."""
    payload = path.read_bytes()
    payload = payload.replace(b"\r\n", b"\n")
    payload = payload.replace(b"\r", b"\n")

    return hashlib.sha256(payload).hexdigest()


def source_sha256(name: str, path: Path) -> str:
    """Hash a verified source using its declared byte policy."""
    if name in NORMALIZED_TEXT_SOURCES:
        return sha256_normalized_text(path)

    return sha256(path)


def verify_sources() -> None:
    for name, path in SOURCE_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing qualitative source: {path}"
            )

        observed = source_sha256(name, path)
        expected = EXPECTED_SHA256[name]

        if observed.lower() != expected.lower():
            hash_kind = (
                "normalized SHA-256"
                if name in NORMALIZED_TEXT_SOURCES
                else "SHA-256"
            )

            raise RuntimeError(
                f"Unexpected {hash_kind} for {path}: "
                f"{observed}; expected {expected}"
            )


def load_archival_module() -> ModuleType:
    module_name = "_wallpath_qualitative_final_v4"

    specification = importlib.util.spec_from_file_location(
        module_name,
        ARCHIVAL_SCRIPT,
    )

    if (
        specification is None
        or specification.loader is None
    ):
        raise RuntimeError(
            f"Unable to load archival script: {ARCHIVAL_SCRIPT}"
        )

    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)

    return module


def patch_paths(
    module: ModuleType,
    output_dir: Path,
) -> None:
    file_replacements = {
        "selected_task3_cases.npz": (
            DATA_DIR / "selected_task3_cases.npz"
        ),
        "selected_case_validation.csv": (
            DATA_DIR / "selected_case_validation.csv"
        ),
        "selected_case_metadata.json": (
            DATA_DIR / "selected_case_metadata.json"
        ),
    }

    for attribute, value in list(vars(module).items()):
        if not isinstance(value, Path):
            continue

        upper = attribute.upper()

        if value.name in file_replacements:
            setattr(
                module,
                attribute,
                file_replacements[value.name],
            )
            continue

        if upper == "AUDIT_DIR":
            setattr(
                module,
                attribute,
                PACKAGE_ROOT,
            )
            continue

        if (
            "OUTPUT" in upper
            and "DIR" in upper
        ):
            setattr(
                module,
                attribute,
                output_dir,
            )

    # Explicit common names provide a safeguard against future refactoring.
    explicit_paths = {
        "AUDIT_DIR": PACKAGE_ROOT,
        "NPZ_PATH": DATA_DIR / "selected_task3_cases.npz",
        "VALIDATION_PATH": (
            DATA_DIR / "selected_case_validation.csv"
        ),
        "METADATA_PATH": (
            DATA_DIR / "selected_case_metadata.json"
        ),
        "METADATA_JSON_PATH": (
            DATA_DIR / "selected_case_metadata.json"
        ),
        "OUTPUT_DIR": output_dir,
    }

    for attribute, value in explicit_paths.items():
        if hasattr(module, attribute):
            setattr(module, attribute, value)


def validate_output_directory(output_dir: Path) -> None:
    output_dir = output_dir.resolve()

    forbidden = {
        PACKAGE_ROOT.resolve(),
        DATA_DIR.resolve(),
        SCRIPT_DIR.resolve(),
    }

    if output_dir in forbidden:
        raise RuntimeError(
            f"Unsafe output directory: {output_dir}"
        )

    if output_dir.exists():
        existing = list(output_dir.iterdir())

        if existing:
            raise RuntimeError(
                "Output directory must be absent or empty: "
                f"{output_dir}"
            )
    else:
        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )


def validate_outputs(output_dir: Path) -> None:
    missing = [
        name
        for name in EXPECTED_OUTPUTS
        if not (output_dir / name).is_file()
    ]

    if missing:
        raise RuntimeError(
            "Generator did not create the expected outputs: "
            + ", ".join(missing)
        )

    print("\nGenerated qualitative outputs:")

    for name in EXPECTED_OUTPUTS:
        path = output_dir / name

        print(
            f"  {name}: "
            f"{path.stat().st_size} bytes, "
            f"sha256={sha256(path)}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the final WallPath-PI Task 3 "
            "qualitative figures using repository-relative sources."
        )
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help=(
            "New or empty output directory. Existing manuscript "
            "figures are never overwritten."
        ),
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    output_dir = arguments.output_dir.resolve()

    verify_sources()
    validate_output_directory(output_dir)

    module = load_archival_module()
    patch_paths(module, output_dir)

    archival_main = getattr(module, "main", None)

    if not callable(archival_main):
        raise RuntimeError(
            "Archival plotting script has no callable main()."
        )

    archival_main()
    validate_outputs(output_dir)


if __name__ == "__main__":
    main()