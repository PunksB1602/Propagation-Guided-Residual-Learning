from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_qualitative_figures as portable  # noqa: E402


DEFAULT_DPI = 500

MANUSCRIPT_MAPPING = {
    "task3_b23_predictions_v4.pdf":
        "figure_task3_qualitative_predictions.pdf",
    "task3_b23_errors_v4.pdf":
        "figure_task3_qualitative_errors.pdf",
    "supp_source_like_predictions_v4.pdf":
        "figure_supp_task3_source_like_predictions.pdf",
    "supp_source_like_errors_v4.pdf":
        "figure_supp_task3_source_like_errors.pdf",
    "supp_frequency_shift_predictions_v4.pdf":
        "figure_supp_task3_frequency_shift_predictions.pdf",
    "supp_frequency_shift_errors_v4.pdf":
        "figure_supp_task3_frequency_shift_errors.pdf",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest().upper()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate publication-quality WallPath-PI qualitative "
            "figures without modifying the archival-v4 implementation."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "Absent or empty directory outside the reproducibility "
            "package."
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Raster resolution used inside PNG and PDF outputs.",
    )

    return parser.parse_args()


def configure_publication_output(dpi: int) -> None:
    if dpi < 300:
        raise ValueError(
            f"Publication DPI must be at least 300, received {dpi}."
        )

    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["savefig.dpi"] = dpi


def install_publication_save(
    module: ModuleType,
    dpi: int,
) -> None:
    def save_publication(
        figure,
        filename_stem: str,
    ) -> tuple[Path, Path]:
        output_dir = Path(module.OUTPUT_DIR)

        png_path = output_dir / f"{filename_stem}.png"
        pdf_path = output_dir / f"{filename_stem}.pdf"

        for path in (png_path, pdf_path):
            figure.savefig(
                path,
                dpi=dpi,
                bbox_inches="tight",
                facecolor="white",
            )

        plt.close(figure)

        for path in (png_path, pdf_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(
                    f"Missing or empty publication output: {path}"
                )

        return png_path, pdf_path

    module.save = save_publication


def write_publication_manifest(
    output_dir: Path,
    dpi: int,
) -> Path:
    generated = {}

    for path in sorted(output_dir.iterdir()):
        if not path.is_file():
            continue

        generated[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }

    archival_script = (
        SCRIPT_DIR / "plot_qualitative_final_v4_original.py"
    )

    portable_wrapper = (
        SCRIPT_DIR / "generate_qualitative_figures.py"
    )

    manifest = {
        "purpose": (
            "Publication-quality export derived from the verified "
            "archival-v4 qualitative implementation."
        ),
        "dpi": dpi,
        "pdf_fonttype": 42,
        "ps_fonttype": 42,
        "matplotlib_version": matplotlib.__version__,
        "archival_script": {
            "path": str(
                archival_script.relative_to(PACKAGE_ROOT)
            ),
            "sha256": sha256(archival_script),
        },
        "portable_wrapper": {
            "path": str(
                portable_wrapper.relative_to(PACKAGE_ROOT)
            ),
            "sha256": sha256(portable_wrapper),
        },
        "manuscript_mapping": MANUSCRIPT_MAPPING,
        "generated_files": generated,
    }

    manifest_path = (
        output_dir / "publication_export_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return manifest_path


def sha256_normalized_text(path: Path) -> str:
    """Hash text after canonical CRLF/CR-to-LF normalization."""
    payload = path.read_bytes()
    payload = payload.replace(b"\r\n", b"\n")
    payload = payload.replace(b"\r", b"\n")

    digest = hashlib.sha256()
    digest.update(payload)

    return digest.hexdigest().upper()


def verify_sources_portable_checkout() -> None:
    """Verify exact source content independent of checkout EOL style."""
    exact_sources = {
        PACKAGE_ROOT / "data" / "selected_task3_cases.npz":
            "1CDE27E5CBBD24DE2F13ECE3C451DD41EBAF03DB470B3F8399B432E80AF158BF",
        SCRIPT_DIR / "plot_qualitative_final_v4_original.py":
            "D6A628880DE12D5B134380B82456EA9BF7728C0C4FAED188408075677D6BA70A",
        SCRIPT_DIR / "export_selected_task3_cases_original.py":
            "E3A31BADE3854B269DA7957F3329190B16FC115104925CFB26961FDCAEFD24CC",
    }

    normalized_text_sources = {
        PACKAGE_ROOT / "data" / "selected_case_validation.csv":
            "A3E5F31082F32E3C08E61BE648AA34881AC72E74A9BFEB073C8584A8CCB0C54E",
        PACKAGE_ROOT / "data" / "selected_case_metadata.json":
            "25636BD1F2CE44FC08D52603DCFAE827B3EFF059A39928E0ABD5CBD61561D80F",
    }

    for source_path, expected_hash in exact_sources.items():
        if not source_path.is_file():
            raise RuntimeError(
                f"Missing verified source: {source_path}"
            )

        actual_hash = sha256(source_path)

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Unexpected SHA-256 for {source_path}: "
                f"{actual_hash}; expected {expected_hash}"
            )

    for source_path, expected_hash in normalized_text_sources.items():
        if not source_path.is_file():
            raise RuntimeError(
                f"Missing verified text source: {source_path}"
            )

        actual_hash = sha256_normalized_text(source_path)

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Unexpected normalized SHA-256 for {source_path}: "
                f"{actual_hash}; expected {expected_hash}"
            )

    print(
        "Verified qualitative sources, including portable "
        "line-ending normalization for CSV and JSON."
    )


def main() -> None:
    arguments = parse_arguments()

    output_dir = arguments.output_dir.resolve()
    dpi = int(arguments.dpi)

    verify_sources_portable_checkout()
    portable.validate_output_directory(output_dir)

    configure_publication_output(dpi)

    module = portable.load_archival_module()
    portable.patch_paths(module, output_dir)
    install_publication_save(module, dpi)

    archival_main = getattr(module, "main", None)

    if not callable(archival_main):
        raise RuntimeError(
            "Archival plotting module has no callable main()."
        )

    archival_main()
    portable.validate_outputs(output_dir)

    manifest_path = write_publication_manifest(
        output_dir,
        dpi,
    )

    print(
        "\nPublication-quality qualitative export completed."
    )
    print(f"Output directory: {output_dir}")
    print(f"Raster resolution: {dpi} dpi")
    print(f"Publication manifest: {manifest_path}")

    print("\nManuscript filename mapping:")

    for source, destination in MANUSCRIPT_MAPPING.items():
        print(f"  {source} -> {destination}")


if __name__ == "__main__":
    main()
