# 12/19 v31 上板全流程（一键，需板卡已插：COM11 + JTAG）。
# 用法：pwsh -NoProfile -File results\exp\run_v31_board.ps1
# 步骤：烧写 → 5/5 贪心 48/48 + T1/T2 对拍 → 重烧 → E1/E2 → 合并 hw_measure → 填 M → 回填 docs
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

Write-Host "[1/7] 烧写 v31（_program_v31.tcl）..."
Run-Xsdb 'results\_program_v31.tcl' 'results\exp\_prog_v31.log'
if (-not (Select-String -Path 'results\exp\_prog_v31.log' -Pattern '=== RUN ===' -Quiet)) { throw 'program v31 failed; see results\exp\_prog_v31.log' }
Write-Host "      OK（_prog_v31.log）"

Write-Host "[2/7] 上板对拍（_v31_board_all.tcl：5 greedy + T1/T2）..."
Run-Xsdb 'results\_v31_board_all.tcl' 'results\hw_v31_all.log'
if (-not (Select-String -Path 'results\hw_v31_all.log' -Pattern 'TOKENS_DONE' -Quiet)) { throw 'board_all failed; see results\hw_v31_all.log' }
Write-Host "      OK（hw_v31_all.log）"

Write-Host "[3/7] 校验（_v31_verify_board.py）..."
& python -X utf8 'results\_v31_verify_board.py' *> 'results\exp\hw_v31_verify.log'
$vt = Get-Content 'results\exp\hw_v31_verify.log' -Raw
Write-Host $vt
if ($vt -notmatch '5/5 -> ALL 48/48') { throw 'verify failed; see results\exp\hw_v31_verify.log' }

Write-Host "[4/7] 重烧 + E1/E2（run_e1e2_v31.ps1 -Port COM11，约 2 分钟）..."
Run-Xsdb 'results\_program_v31.tcl' 'results\exp\_prog_v31_e1e2.log'
if (-not (Select-String -Path 'results\exp\_prog_v31_e1e2.log' -Pattern '=== RUN ===' -Quiet)) { throw 'reprogram failed; see results\exp\_prog_v31_e1e2.log' }
& pwsh -NoProfile -File 'results\exp\run_e1e2_v31.ps1' -Port COM11 *> 'results\exp\_e1e2_v31_console.log'
if (-not (Test-Path 'results\hw_measure_v31.csv')) { throw 'E1/E2 failed; see results\exp\_e1e2_v31_console.log' }
Write-Host "      OK（hw_measure_v31.csv/log）"

Write-Host "[5/7] 合并 hw_measure.csv ..."
& python -X utf8 'results\exp\_merge_hw_measure_v31.py'
if ($LASTEXITCODE -ne 0) { throw 'merge failed' }

Write-Host "[6/7] 自动填 M（_sec30_M.py）..."
& python -X utf8 'results\exp\_sec30_fill_M.py'
if ($LASTEXITCODE -ne 0) { throw 'fill M failed' }

Write-Host "[7/7] 回填 docs（_patch_sec30.py）..."
& python -X utf8 'results\exp\_patch_sec30.py'
if ($LASTEXITCODE -ne 0) { throw 'patch docs failed（若 _patch_sec30.py 缺 M 字段，先补齐再跑）' }
Write-Host "DONE：docs 已回填。检查 git diff 后 commit + push（recover-v5 + main）。"
