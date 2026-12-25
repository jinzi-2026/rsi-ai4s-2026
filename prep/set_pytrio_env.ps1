# Load the PyTRiO API key saved by `trio login` into the current PowerShell process.
# Usage (dot-source so the env var stays in this shell):
#   . .\prep\set_pytrio_env.ps1
#   . .\prep\set_pytrio_env.ps1 -Direct   # also clear proxy env vars (needed for `trio` on this host)
param([switch]$Direct)

$cfg = Join-Path $env:USERPROFILE '.pytrio\config.toml'
if (-not (Test-Path $cfg)) {
    throw "PyTRiO config not found: $cfg. Run `trio login` first."
}
$line = Get-Content $cfg -Encoding utf8 | Where-Object { $_ -match '^\s*api_key\s*=' } | Select-Object -First 1
if (-not $line -or $line -notmatch 'api_key\s*=\s*"(.*)"') {
    throw "Could not read api_key from $cfg."
}
$env:PYTRIO_API_KEY = $Matches[1]

if ($Direct) {
    foreach ($k in 'HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','http_proxy','https_proxy','all_proxy','no_proxy') {
        Remove-Item -Path "Env:$k" -ErrorAction SilentlyContinue
    }
}

Write-Host "PYTRIO_API_KEY loaded from $cfg (value not printed)."
