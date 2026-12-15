param([string]$Port="COM11",[int]$Baud=115200,[string]$Log="results\fw\uart_after.log")
# 完整验收抓取：
#  1) 先开串口（确保能捕获 dow+con 之后的启动 banner）
#  2) 调 xsdb 执行 results/fw/_run_fw2.tcl（stop -> dow -> con）
#  3) 空闲 ~32 s：验证 [tick] 10/20/30 s 各一行、40 s 后不再打印
#  4) 空回车（默认 prompt）
#  5) ROME0: 连续两次（确定性，各应 48 token）
#  6) 退格测试：ROME0X + BS + ':' => ROME0:
#  7) CRLF 测试：ROME0: + CRLF，LF 应被吃掉（只跑一次，不产生空回车）
Add-Type -AssemblyName System.IO.Ports -ErrorAction SilentlyContinue
$sp = [System.IO.Ports.SerialPort]::new($Port, [int]$Baud, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.Handshake = [System.IO.Ports.Handshake]::None
$sp.ReadTimeout = 200
$sp.WriteTimeout = 1000
$sp.DtrEnable = $false
$sp.RtsEnable = $false
function Read-For([int]$ms) {
    $sb = New-Object System.Text.StringBuilder
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.ElapsedMilliseconds -lt $ms) {
        try { $s = $sp.ReadExisting(); if ($s.Length -gt 0) { [void]$sb.Append($s) } } catch {}
        Start-Sleep -Milliseconds 20
    }
    return $sb.ToString()
}
$out = New-Object System.Text.StringBuilder
$sp.Open()
Start-Sleep -Milliseconds 200
[void]$out.Append("### [0] serial open, issue dow+con @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$t0 = Get-Date
& 'D:\Xilinx\Vivado\2020.2\bin\xsdb.bat' -eval "source results/fw/_run_fw2.tcl" 2>&1 | ForEach-Object { [void]$out.Append("### xsdb: $_`r`n") }
[void]$out.Append("### [1] dow+con done @ $(Get-Date -Format 'HH:mm:ss.fff'), idle read to t+34s`r`n")
$elapsed = [int]((Get-Date) - $t0).TotalMilliseconds
$idle = 34000 - $elapsed
if ($idle -lt 1000) { $idle = 1000 }
$r = Read-For $idle; [void]$out.Append($r)
[void]$out.Append("`r`n### [2] send: empty Enter (default prompt) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("`r")
Start-Sleep -Milliseconds 50
$r = Read-For 5500; [void]$out.Append($r)
[void]$out.Append("`r`n### [3] send: ROME0: + Enter (1st) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("ROME0:`r")
Start-Sleep -Milliseconds 50
$r = Read-For 5000; [void]$out.Append($r)
[void]$out.Append("`r`n### [4] send: ROME0: + Enter (2nd, determinism) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("ROME0:`r")
Start-Sleep -Milliseconds 50
$r = Read-For 5000; [void]$out.Append($r)
[void]$out.Append("`r`n### [5] send: ROME0X + BS + ':' + Enter (backspace) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("ROME0X")
Start-Sleep -Milliseconds 100
$sp.Write([char]0x08)
Start-Sleep -Milliseconds 100
$sp.Write(":`r")
Start-Sleep -Milliseconds 50
$r = Read-For 5000; [void]$out.Append($r)
[void]$out.Append("`r`n### [6] send: ROME0: + CRLF (LF must be swallowed) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("ROME0:`r`n")
Start-Sleep -Milliseconds 50
$r = Read-For 6000; [void]$out.Append($r)
$sp.Close()
Set-Content -LiteralPath $Log -Value $out.ToString() -Encoding UTF8
Write-Host "WROTE $Log ($($out.Length) chars)"
