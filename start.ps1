$ErrorActionPreference = "Stop"
$projectPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw "Project environment missing. Create .venv and install requirements.txt first."
}
Push-Location $PSScriptRoot
try {
    & $projectPython -c "import streamlit, langchain_google_genai"
    if ($LASTEXITCODE -ne 0) {
        throw "Missing dependencies. Run: .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    }
    & $projectPython -m streamlit run (Join-Path $PSScriptRoot "app.py")
} finally {
    Pop-Location
}
