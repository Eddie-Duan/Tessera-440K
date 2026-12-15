param([string]$Port="COM11",[int]$Baud=115200,[string]$Log="results\fw\uart_after.log")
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
[void]$out.Append("### [A] boot prompt already buffered @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$r = Read-For 600; [void]$out.Append($r)
[void]$out.Append("`r`n### [B] send: empty Enter (default prompt) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("`r")
Start-Sleep -Milliseconds 50
$r = Read-For 4000; [void]$out.Append($r)
[void]$out.Append("`r`n### [C] send: ROME0: + Enter @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("ROME0:`r")
Start-Sleep -Milliseconds 50
$r = Read-For 4000; [void]$out.Append($r)
[void]$out.Append("`r`n### [D] send: ROME0: + Enter (2nd, check determinism) @ $(Get-Date -Format 'HH:mm:ss.fff')`r`n")
$sp.Write("ROME0:`r")
Start-Sleep -Milliseconds 50
$r = Read-For 4000; [void]$out.Append($r)
$sp.Close()
Set-Content -LiteralPath $Log -Value $out.ToString() -Encoding UTF8
$out.ToString()
