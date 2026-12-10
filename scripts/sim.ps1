# Tessera-440K · 单元仿真一键脚本
# 用法：pwsh -File scripts\sim.ps1 [-Tb tb_gemm_row]
#
# 注意（Windows/本机）：xvlog/xelab/xsim 是 .bat 包装，PowerShell 直接 `|`/`*>` 重定向
# 会卡住不返回，所以一律用 Start-Process -Wait + -RedirectStandardOutput/Error。
# xsim 的 plusarg 也必须把引号写进参数本身（'-testplusarg "ng=8"'），否则它会把
# "ng=7" 拆成两个 token 并报 "Expected a switch but found 7"。
param([string]$Tb = "all")
$ErrorActionPreference = "Continue"
$bin = "D:\Xilinx\Vivado\2020.2\bin"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path results | Out-Null

# rtl\*.sv 是全部实现；rtl\*.v 只有 tess_axil.v（BD 用的 Verilog 薄壳，tb_axil 例化它）
$rtl = @(Get-ChildItem rtl\*.sv | ForEach-Object { $_.FullName }) `
     + @(Get-ChildItem rtl\*.v  -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
$list = if ($Tb -eq "all") { Get-ChildItem tb\tb_*.sv | ForEach-Object { $_.FullName } }
        else { (Join-Path $root "tb\$Tb.sv") }

$p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xvlog.bat" `
     -ArgumentList (@("-sv", "-i", "rtl") + $rtl + $list) `
     -RedirectStandardOutput "results\xvlog_sim.log" -RedirectStandardError "results\xvlog_sim.err"
if ($p.ExitCode -ne 0) { Get-Content results\xvlog_sim.log | Select-String 'ERROR' | Select-Object -First 20; exit 1 }

$fail = 0
$py = "C:\Users\DUANboyang\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
foreach ($f in $list) {
  $name = [IO.Path]::GetFileNameWithoutExtension($f)
  $p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xelab.bat" `
       -ArgumentList @($name, "-s", "snap_$name") `
       -RedirectStandardOutput "results\xelab_$name.log" -RedirectStandardError "results\xelab_$name.err"
  if ($p.ExitCode -ne 0) { "$name : xelab FAIL"; $fail++; continue }

  if ($name -eq "tb_model") {
    # 整模型：prefill + 7 个 decode（共 8 步 = 4096 个 logits），再由 Python 与 golden 对拍
    $p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xsim.bat" `
         -ArgumentList @("snap_$name", "-R", '-testplusarg "ng=8"') `
         -RedirectStandardOutput "results\xsim_$name.log" -RedirectStandardError "results\xsim_$name.err"
    $p = Start-Process -Wait -NoNewWindow -PassThru -FilePath $py -ArgumentList 'tools\tessera\compare_e2e.py' `
         -RedirectStandardOutput "results\_cmp_out.log" -RedirectStandardError "results\_cmp_err.log"
    $bad = (Get-Content "results\e2e_compare.log" -ErrorAction SilentlyContinue | Select-String '不一致|FAIL')
    if ($bad) { "tb_model : E2E FAIL"; $fail++ } else { "tb_model : E2E PASS（8 步 × 512 logits）" }
    continue
  }

  $p = Start-Process -Wait -NoNewWindow -PassThru -FilePath "$bin\xsim.bat" `
       -ArgumentList @("snap_$name", "-R") `
       -RedirectStandardOutput "results\xsim_$name.log" -RedirectStandardError "results\xsim_$name.err"
  $hit = Get-Content "results\xsim_$name.log" -ErrorAction SilentlyContinue | Select-String '^\[PASS\]|^\[FAIL\]'
  if ($hit) { "$name : $($hit[0].Line)" } else { "$name : NO RESULT"; $fail++ }
  if ($hit -and $hit[0].Line -match 'FAIL') { $fail++ }
}
if ($fail -eq 0) { "ALL PASS" } else { "$fail FAILED"; exit 1 }
