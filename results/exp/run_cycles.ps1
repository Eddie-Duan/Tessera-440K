$ErrorActionPreference = "Continue"
$bin = "D:\Xilinx\Vivado\2020.2\bin"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$rtl = @(Get-ChildItem rtl\*.sv | ForEach-Object { $_.FullName })
$tb  = (Join-Path $root "results\exp\tb_cycles.sv")
$p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xvlog.bat" -ArgumentList (@("-sv","-i","rtl") + $rtl + @($tb)) -RedirectStandardOutput "results\xvlog_cyc.log" -RedirectStandardError "results\xvlog_cyc.err"
if ($p.ExitCode -ne 0) { Get-Content results\xvlog_cyc.log | Select-String 'ERROR' | Select-Object -First 10; exit 1 }
$p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xelab.bat" -ArgumentList @("tb_cycles","-s","snap_tb_cycles") -RedirectStandardOutput "results\xelab_cyc.log" -RedirectStandardError "results\xelab_cyc.err"
if ($p.ExitCode -ne 0) { Get-Content results\xelab_cyc.log | Select-String 'ERROR' | Select-Object -First 10; exit 1 }
$p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xsim.bat" -ArgumentList @("snap_tb_cycles","-R",'-testplusarg "ng=8"') -RedirectStandardOutput "results\xsim_cycles.log" -RedirectStandardError "results\xsim_cycles.err"
"xsim exit=$($p.ExitCode)"; Get-Content results\xsim_cycles.log -Tail 8
