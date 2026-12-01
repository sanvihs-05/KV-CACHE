<#
  Start the kvwear live GPU dashboard in WSL and open it in the default browser.
    powershell -ExecutionPolicy Bypass -File windows\dashboard.ps1
  Before presenting: plug the laptop in, set Windows power mode to "Best performance" and the
  laptop vendor's app to its performance mode (otherwise the GPU clock may be capped; the
  dashboard shows a warning badge when that happens). Ctrl+C in this window stops the server.
#>
param([string]$Distro = "Ubuntu-22.04", [int]$Port = 8765)
$repo = (Resolve-Path "$PSScriptRoot\..").Path
$wslRepo = (wsl -d $Distro -- wslpath -a ($repo -replace '\\', '/')).Trim()
Start-Job -ScriptBlock {
    param($p)
    for ($i = 0; $i -lt 90; $i++) {
        try { Invoke-WebRequest -UseBasicParsing "http://localhost:$p/api/telemetry" -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 2 }
    }
    Start-Process "http://localhost:$p"
} -ArgumentList $Port | Out-Null
wsl -d $Distro -- bash -c "cd '$wslRepo' && bash linux/dashboard.sh --port $Port"
