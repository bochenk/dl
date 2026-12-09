# Windows 端 CPU 溫度監控 + 訓練溫度保護
# - 從 LibreHardwareMonitor 的 Remote Web Server 讀 CPU 溫度，每 2 秒寫到 logs\cpu_temp.txt（「溫度 unix時間」）
# - CPU >= MaxTemp 時暫停 WSL 裡所有 train_dqn.py 行程（SIGSTOP），降到 <= ResumeTemp 再恢復（SIGCONT）
#   不需要重開訓練；讀不到溫度超過 30 秒也會暫停（fail-safe）
#
# 前置：以系統管理員身分執行 LibreHardwareMonitor，Options → Remote Web Server → Run（port 8085）
# 執行：powershell -ExecutionPolicy Bypass -File temp_monitor.ps1
param([int]$Port = 8085, [int]$Interval = 2, [double]$MaxTemp = 78, [double]$ResumeTemp = 70)

$out = Join-Path $PSScriptRoot "logs\cpu_temp.txt"
$log = Join-Path $PSScriptRoot "logs\temp_guard.log"
New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null

function Get-Temps($node, $inCpu) {
    $isCpu = $inCpu -or ($node.ImageURL -match "cpu")
    if ($isCpu -and $node.Type -eq "Temperature" -and $node.Text -notmatch "Distance" -and $node.Value -match "([\d.]+)") {
        [pscustomobject]@{ Name = $node.Text; Value = [double]$Matches[1] }
    }
    foreach ($c in $node.Children) { Get-Temps $c $isCpu }
}

function Write-Log($msg) {
    $line = "{0} {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg
    Add-Content -Encoding utf8 $log $line
    Write-Host "`n$line"
}

function Set-Training($signal) {
    # 用 [t] 避免 pkill 比對到自己這條指令
    wsl -e bash -c "pkill -$signal -f '[t]rain_dqn.py'" | Out-Null
}

$paused = $false
$lastOk = Get-Date
$maxSeen = 0
Write-Host "CPU 溫度監控中（>= $MaxTemp°C 暫停訓練，<= $ResumeTemp°C 恢復）→ $out"
while ($true) {
    $t = $null
    try {
        $data = Invoke-RestMethod "http://localhost:$Port/data.json" -TimeoutSec 3
        $temps = @(Get-Temps $data $false)
        $pkg = $temps | Where-Object { $_.Name -match "Package" } | Select-Object -First 1
        $t = if ($pkg) { $pkg.Value } else { ($temps | Measure-Object Value -Maximum).Maximum }
    } catch { }

    if ($null -ne $t) {
        $lastOk = Get-Date
        $maxSeen = [Math]::Max($maxSeen, $t)
        [IO.File]::WriteAllText($out, "$t $([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())")
        Write-Host -NoNewline ("`rCPU {0}°C（最高 {1}°C）{2}   " -f $t, $maxSeen, $(if ($paused) { "[訓練暫停中]" } else { "" }))
        if (-not $paused -and $t -ge $MaxTemp) {
            Set-Training "STOP"; $paused = $true
            Write-Log "CPU $t°C >= $MaxTemp°C，暫停訓練"
        } elseif ($paused -and $t -le $ResumeTemp) {
            Set-Training "CONT"; $paused = $false
            Write-Log "CPU $t°C <= $ResumeTemp°C，恢復訓練"
        }
    } elseif (-not $paused -and ((Get-Date) - $lastOk).TotalSeconds -gt 30) {
        Set-Training "STOP"; $paused = $true
        Write-Log "讀不到 CPU 溫度超過 30 秒，暫停訓練（LibreHardwareMonitor 的 web server 有開嗎？）"
    }
    Start-Sleep -Seconds $Interval
}
