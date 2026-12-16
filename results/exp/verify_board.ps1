# verify_board.ps1 — 板卡重连后一键验收 v25/v26（v24 亦可）
#   pwsh -File results\exp\verify_board.ps1 -Ver v26
# 步骤：查板 → 烧 bit+ELF → JTAG 48/48 对拍 → 校验 golden → 重烧（让固件回到 prompt 循环）→ 串口 E1/E2 → 并入 hw_measure.csv
param([string]$Ver = "v26", [string]$Port = "COM11")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo

function Die($m) { Write-Host "[FAIL] $m"; exit 1 }

$ports = [System.IO.Ports.SerialPort]::GetPortNames()
$ftdi = @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -match 'CH340|FT2232|USB Serial' })
Write-Host "[check] 串口端口: [$($ports -join ',')]  串口设备: $($ftdi.Count) 个"
$bit = "results\bit_$Ver\tessera_ps_$Ver.bit"
if (-not (Test-Path $bit)) { Die "找不到 $bit" }
$xsdb = "D:\Xilinx\Vivado\2020.2\bin\xsdb.bat"
if (-not (Test-Path $xsdb)) { Die "找不到 xsdb: $xsdb" }
$t = & $xsdb -eval "connect; targets" 2>&1 | Out-String
if ($t -notmatch 'xc7z020') { Die "JTAG 无目标（板卡未连接？）:`n$t" }
Write-Host "[check] JTAG: xc7z020 OK"

# 1) 烧录（board_all 结尾会 rst + stop，先烧再跑）
& $xsdb -eval "source results/_program_$Ver.tcl" 2>&1 | Out-String | Write-Host
# 2) JTAG 对拍（5 prompt 贪心 48 + 采样 T1 x2 + T2）
& $xsdb -eval "source results/_${Ver}_board_all.tcl" 2>&1 | Out-String | Write-Host
# 3) 校验
python "results\_${Ver}_verify_board.py"
if ($LASTEXITCODE -ne 0) { Die "verify_board 失败（见上）" }
# 4) 重烧：board_all 结束时 ARM 停止，串口测试需要固件重新进入 prompt 循环
& $xsdb -eval "source results/_program_$Ver.tcl" 2>&1 | Out-String | Write-Host
Start-Sleep -Seconds 3
# 5) 串口 E1/E2
$csv = "results\hw_measure_$Ver.csv"
& pwsh -NoProfile -File "results\exp\run_e1e2_$Ver.ps1" -Port $Port
if (-not (Test-Path $csv)) { Die "未生成 $csv（串口无输出？检查 COM13/COM7 或固件是否在跑）" }
Write-Host "[ok] E1/E2 -> $csv"
# 6) 并入 hw_measure.csv
python "results\exp\_merge_hw_measure_$Ver.py"
Write-Host "[done] $Ver 验收完成。请把 results\hw_measure_$Ver.log 与 hw_{$Ver}_all.log 归档并更新 docs/90 台账。"
