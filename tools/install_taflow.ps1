# Installs taflow's prebuilt private wheel into the Python you choose (Windows).
# No Rust toolchain is needed: pip only unpacks a compiled wheel.
#
# taflow is not on PyPI. Its wheels are assets of a release in the private GitHub repository
# manojvermamv/taflow, so this needs the GitHub CLI logged in with access (`gh auth login`).
# All wheels of the release are downloaded and pip picks the one for this platform; if none
# fits, pip fails (it never tries to compile taflow).
#
# Usage (PowerShell), for example into a project's virtual environment:
#   .\install_taflow.ps1 -Python <project>\.venv\Scripts\python.exe
#   .\install_taflow.ps1 -Python python -Version vX.Y.Z
#
# Then in Python:  import taflow
param(
    [string]$Python = "python",
    [string]$Version = "",          # release tag, for example v1.2.3; empty = latest release
    [string]$Repo = "manojvermamv/taflow"
)
# Not "Stop": Windows PowerShell 5.1 would treat any warning a native program (pip, gh) prints on
# stderr as fatal. Each step checks its exit code instead.
$ErrorActionPreference = "Continue"

# A new, empty folder per run (never a shared fixed path), removed again even if a step fails.
$dir = Join-Path ([System.IO.Path]::GetTempPath()) ("taflow-wheels-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $dir | Out-Null
try {
    $tagArgs = @()
    if ($Version) { $tagArgs = @($Version) }
    gh release download @tagArgs -R $Repo -p "taflow-*.whl" -D $dir
    if ($LASTEXITCODE -ne 0) { throw "gh release download failed (is 'gh auth login' done, and does the release exist?)" }

    & $Python -m pip install --only-binary=:all: numpy
    if ($LASTEXITCODE -ne 0) { throw "pip install numpy failed" }
    & $Python -m pip install --force-reinstall --no-deps --no-index --only-binary=:all: --find-links $dir taflow
    if ($LASTEXITCODE -ne 0) { throw "pip install taflow failed (no wheel for this platform?)" }
    & $Python -c "import taflow; print('taflow', taflow.__version__, 'installed:', taflow.__file__)"
}
finally {
    Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
}
