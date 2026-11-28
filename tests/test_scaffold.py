"""Sanity checks for the initial repository scaffold."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_documents_exist() -> None:
    """Shared project instructions and architecture documents are present."""
    required = [
        ROOT / "README.md",
        ROOT / "docs" / "PROJECT_CONTEXT.md",
        ROOT / "docs" / "PROJECT_ARCHITECTURE.md",
        ROOT / "docs" / "DATA_HANDOFF.md",
        ROOT / "docs" / "DATA_PIPELINE_HANDOFF.md",
        ROOT / "docs" / "DEVELOPMENT_LOG.md",
        ROOT / "docs" / "DECISIONS.md",
    ]
    assert all(path.is_file() for path in required)


def test_expected_source_packages_exist() -> None:
    """Each planned source package has an initial package marker."""
    package_names = ["common", "development", "validation", "serving", "monitoring"]
    assert all((ROOT / "src" / name / "__init__.py").is_file() for name in package_names)
