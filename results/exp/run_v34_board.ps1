# 12/21 v34 上板全流程（一键，需板卡已插：COM11 + JTAG）。
# 用法：pwsh -NoProfile -File results\exp\run_v34_board.ps1
# 步骤：烧写 → 5/5 贪心 48/48 + T1/T2 对拍 → 重烧 → E1/E2 → 合并 hw_measure。
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K'
Set-Location $repo
$xsdb = 'D:\Xilinx\Vivado\2020.2\bin\xsdb.bat'
if (-not (Test-Path $xsdb)) { throw "xsdb.bat not found: $xsdb" }
$ports = [System.IO.Ports.SerialPort]::GetPortNames()
if ($ports -notcontains 'COM11') { throw "COM11 不在（ports=[$($ports -join ',')]）；请先插板（供电 + JTAG + USB 串口）" }

function Run-Xsdb($tcl, $log) {
    & $xsdb $tcl *> $log
    if ($LASTEXITCODE -ne 0 -and -not (Select-String -Path $log -Pattern '=== RUN ===|TOKENS_DONE' -Quiet)) {
        throw "xsdb failed for $tcl (exit $LASTEXITCODE); see $log"
    }
}

Write-Host "[1/5] 烧写 v34（_program_v34.tcl）..."
Run-Xsdb 'results\_program_v34.tcl' 'results\exp\_prog_v34.log'
if (-not (Select-String -Path 'results\exp\_prog_v34.log' -Pattern '=== RUN ===' -Quiet)) { throw 'program v34 failed; see results\exp\_prog_v34.log' }
Write-Host "      OK（_prog_v34.log）"

Write-Host "[2/5] 上板对拍（_v34_board_all.tcl：5 greedy + T1/T2）..."
Run-Xsdb 'results\_v34_board_all.tcl' 'results\hw_v34_all.log'
if (-not (Select-String -Path 'results\hw_v34_all.log' -Pattern 'TOKENS_DONE' -Quiet)) { throw 'board_all failed; see results\hw_v34_all.log' }
Write-Host "      OK（hw_v34_all.log）"

Write-Host "[3/5] 校验（_v34_verify_board.py）..."
& python -X utf8 'results\_v34_verify_board.py' *> 'results\exp\hw_v34_verify.log'
$vt = Get-Content 'results\exp\hw_v34_verify.log' -Raw
Write-Host $vt
if ($vt -notmatch '5/5 -> ALL 48/48') { throw 'verify failed; see results\exp\hw_v34_verify.log' }

Write-Host "[4/5] 重烧 + E1/E2（run_e1e2_v34.ps1 -Port COM11，约 2 分钟）..."
Run-Xsdb 'results\_program_v34.tcl' 'results\exp\_prog_v34_e1e2.log'
if (-not (Select-String -Path 'results\exp\_prog_v34_e1e2.log' -Pattern '=== RUN ===' -Quiet)) { throw 'reprogram failed; see results\exp\_prog_v34_e1e2.log' }
& pwsh -NoProfile -File 'results\exp\run_e1e2_v34.ps1' -Port COM11 *> 'results\exp\_e1e2_v34_console.log'
if (-not (Test-Path 'results\hw_measure_v34.csv')) { throw 'E1/E2 failed; see results\exp\_e1e2_v34_console.log' }
Write-Host "      OK（hw_measure_v34.csv/log）"

Write-Host "[5/5] 合并 hw_measure.csv ..."
& python -X utf8 'results\exp\_merge_hw_measure_v34.py'
if ($LASTEXITCODE -ne 0) { throw 'merge failed' }
Write-Host "DONE：v34 上板数据就绪（hw_v34_all.log / hw_v34_verify.log / hw_measure_v34.csv / hw_measure.csv）。"
