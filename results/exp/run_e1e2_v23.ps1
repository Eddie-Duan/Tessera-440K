param([string]$Port="COM11",[int]$Baud=115200)
Add-Type -AssemblyName System.IO.Ports -ErrorAction SilentlyContinue
$sp = [System.IO.Ports.SerialPort]::new($Port, [int]$Baud, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.Handshake = [System.IO.Ports.Handshake]::None
$sp.ReadTimeout = 200; $sp.WriteTimeout = 1000
$sp.DtrEnable = $false; $sp.RtsEnable = $false
function Read-For([int]$ms) {
    $sb = New-Object System.Text.StringBuilder
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.ElapsedMilliseconds -lt $ms) {
        try { $s = $sp.ReadExisting(); if ($s.Length -gt 0) { [void]$sb.Append($s) } } catch {}
        Start-Sleep -Milliseconds 15
    }
    return $sb.ToString()
}
$prompts = @(
  @{k='P1_a';      t='a'},
  @{k='P2_ab';     t='ab'},
  @{k='P3_abc';    t='abc'},
  @{k='P4_abcd';   t='abcd'},
  @{k='P5_romeo';  t='ROMEO:'},
  @{k='P6_zzz';    t='zzzzzzzz'},
  @{k='P7_itwas';  t='It was the best of times, it was'},
  @{k='P8_the10';  t='the the the the the the the the the the'},
  @{k='P9_the20';  t=('the ' * 20).Trim()},
  @{k='P10_the32'; t=('the ' * 32).Trim()}
)
$sp.Open()
Start-Sleep -Milliseconds 300
[void](Read-For 400)
$log = New-Object System.Text.StringBuilder
$rows = @()
foreach ($p in $prompts) {
    foreach ($rep in 1..2) {
        [void]$log.Append("`n### [$($p.k)] rep=$rep send=$(Get-Date -Format 'HH:mm:ss.fff')`r`n")
        $sp.Write($p.t + "`r")
        Start-Sleep -Milliseconds 40
        $r = Read-For 1500
        [void]$log.Append($r)
        $mEnc = [regex]::Match($r, '\[enc\] ids=\[([0-9, ]*)\]')
        $mPerf = [regex]::Match($r, '\[perf\] TTFT=([0-9.]+)ms(?: TPOT=([0-9.]+)ms decode=([0-9.]+) tok/s e2e=([0-9.]+) tok/s \((\d+) tok, ([0-9.]+)ms\))?')
        $mEos = $r -match '\[eos\]'
        if ($mEnc.Success -and $mPerf.Success) {
            $ids = $mEnc.Groups[1].Value -split ',\s*'
            $rows += [pscustomobject]@{
                prompt=$p.k; np=$ids.Count; rep=$rep
                ttft_ms=[double]$mPerf.Groups[1].Value
                tpot_ms=if ($mPerf.Groups[2].Success) { [double]$mPerf.Groups[2].Value } else { 0 }
                decode_toks=if ($mPerf.Groups[5].Success) { [int]$mPerf.Groups[5].Value } else { 1 }
                eos=[bool]$mEos
                enc=$mEnc.Groups[1].Value
            }
        } else {
            Write-Host "PARSE FAIL for $($p.k) rep=$rep; raw tail: $($r.Substring([Math]::Max(0,$r.Length-200)))"
        }
    }
}
$sp.Close()
Set-Content -LiteralPath results\hw_measure_v23.log -Value $log.ToString() -Encoding UTF8
$rows | Export-Csv -NoTypeInformation -Encoding UTF8 results\hw_measure_v23.csv
$rows | Format-Table prompt,np,rep,ttft_ms,tpot_ms,decode_toks,eos -AutoSize
