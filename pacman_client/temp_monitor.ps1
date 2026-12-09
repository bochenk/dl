# Windows 端 CPU 溫度監控：從 LibreHardwareMonitor 的 Remote Web Server 讀 CPU 溫度，
# 每 2 秒寫到 logs\cpu_temp.txt（內容：「溫度 unix時間」），train_dqn.py 會讀這個檔案。
#
# 前置：以系統管理員身分執行 LibreHardwareMonitor，Options → Remote Web Server → Run（預設 port 8085）
# 執行：powershell -ExecutionPolicy Bypass -File temp_monitor.ps1
param([int]$Port = 8085, [int]$Interval = 2)

$out = Join-Path $PSScriptRoot "logs\cpu_temp.txt"
New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null

function Get-Temps($node, $inCpu) {
    $isCpu = $inCpu -or ($node.ImageURL -match "cpu")
    if ($isCpu -and $node.Type -eq "Temperature" -and $node.Value -match "([\d.]+)") {
        [pscustomobject]@{ Name = $node.Text; Value = [double]$Matches[1] }
    }
    foreach ($c in $node.Children) { Get-Temps $c $isCpu }
}

Write-Host "CPU 溫度監控中 → $out（Ctrl+C 結束）"
while ($true) {
    try {
        $data = Invoke-RestMethod "http://localhost:$Port/data.json" -TimeoutSec 3
        $temps = @(Get-Temps $data $false)
        $pkg = $temps | Where-Object { $_.Name -match "Package" } | Select-Object -First 1
        $t = if ($pkg) { $pkg.Value } else { ($temps | Measure-Object Value -Maximum).Maximum }
        if ($null -ne $t) {
            $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
            [IO.File]::WriteAllText($out, "$t $now")
            Write-Host -NoNewline "`rCPU $t °C   "
        }
    } catch {
        Write-Host -NoNewline "`r讀不到 LibreHardwareMonitor（$($_.Exception.Message)）"
    }
    Start-Sleep -Seconds $Interval
}
