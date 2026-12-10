# Quality gate (Windows): ruff (if available) + pytest. Mirrors .github/workflows/ci.yml.
$ErrorActionPreference = "Continue"
python -m ruff check src tests scripts
if ($LASTEXITCODE -ne 0) { Write-Host "ruff: issues above (or ruff not installed: pip install ruff)" }
python -m pytest tests -q
exit $LASTEXITCODE
