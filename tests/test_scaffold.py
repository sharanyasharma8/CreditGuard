"""Sanity checks for the repository structure."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_documents_exist() -> None:
    """Core project documentation is present."""
    required = [
        ROOT / "README.md",
        ROOT / "docs" / "data_audit.md",
        ROOT / "docs" / "PROJECT_ARCHITECTURE.md",
        ROOT / "docs" / "DEVELOPMENT_LOG.md",
        ROOT / "docs" / "DECISIONS.md",
    ]
    assert all(path.is_file() for path in required)


def test_expected_source_packages_exist() -> None:
    """Each source package has an importable package marker."""
    package_names = ["common", "development", "validation", "serving", "monitoring"]
    assert all((ROOT / "src" / name / "__init__.py").is_file() for name in package_names)
