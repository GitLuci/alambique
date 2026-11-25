# Install the versioned pre-commit hook into this clone (Windows PowerShell).
$root = git rev-parse --show-toplevel
$hooks = git rev-parse --git-path hooks
Copy-Item (Join-Path $root "scripts/pre-commit") (Join-Path $hooks "pre-commit") -Force
Write-Output "pre-commit hook installed (Git for Windows runs it with its bundled sh)"
