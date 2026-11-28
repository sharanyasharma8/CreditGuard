"""Sanity checks for required CreditGuard project documentation and packages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_documents_exist() -> None:
    """Neutral project standards and current architecture documents are present."""
    required = [
        ROOT / "README.md",
        ROOT / "docs" / "PROJECT_STANDARDS.md",
        ROOT / "docs" / "PROJECT_ARCHITECTURE.md",
        ROOT / "docs" / "DEVELOPMENT_LOG.md",
        ROOT / "docs" / "DECISIONS.md",
        ROOT / "docs" / "LOCAL_DEMO_RUNBOOK.md",
        ROOT / "docs" / "RELEASE_CHECKLIST.md",
        ROOT / "docs" / "RELEASE_READINESS_SCORECARD.md",
        ROOT / "docs" / "ENVIRONMENT_AND_CI_MATRIX.md",
        ROOT / "docs" / "SOLO_PROJECT_AUDIT.md",
    ]
    assert all(path.is_file() for path in required)


def test_expected_source_packages_exist() -> None:
    """Each project component package has a package marker."""
    package_names = ["common", "development", "validation", "serving", "monitoring"]
    assert all((ROOT / "src" / name / "__init__.py").is_file() for name in package_names)
