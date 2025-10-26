param(
    [switch]$Install
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -LiteralPath $MyInvocation.MyCommand.Path
$rootDir = Split-Path -LiteralPath $here
Set-Location -LiteralPath $rootDir

# 日志目录
$newLogDir = Join-Path $rootDir 'logs'
if (-not (Test-Path $newLogDir)) { New-Item -ItemType Directory -Force -Path $newLogDir | Out-Null }
$logFile = Join-Path $newLogDir "startup_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"

# 可选：创建与安装依赖
if ($Install) {
  try {
    if (-not (Test-Path (Join-Path $rootDir '.venv'))) { python -m venv (Join-Path $rootDir '.venv') | Tee-Object -FilePath $logFile -Append }
    if (Test-Path (Join-Path $rootDir '.venv\Scripts\Activate.ps1')) { . (Join-Path $rootDir '.venv\Scripts\Activate.ps1') }
    pip install -r (Join-Path $rootDir 'requirements.txt') | Tee-Object -FilePath $logFile -Append
  } catch {
    "[INSTALL ERROR] $_" | Tee-Object -FilePath $logFile -Append
    Read-Host "依赖安装失败，按回车退出..." | Out-Null
    exit 1
  }
}

# 进入 venv（如果存在）
$venvActivate = Join-Path $rootDir '.venv\Scripts\Activate.ps1'
if (Test-Path $venvActivate) { . $venvActivate }

# 运行应用，捕获输出
$exitCode = 0
try {
  "[INFO] Launching app at $(Get-Date)" | Tee-Object -FilePath $logFile -Append
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = "python"
  $psi.Arguments = '"' + (Join-Path $rootDir 'main.py') + '"'
  $psi.WorkingDirectory = $rootDir
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.UseShellExecute = $false
  $proc = New-Object System.Diagnostics.Process
  $proc.StartInfo = $psi
  $started = $proc.Start()
  if ($started) {
    $stdout = $proc.StandardOutput.ReadToEnd()
    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()
    $exitCode = $proc.ExitCode
    if ($stdout) { $stdout | Tee-Object -FilePath $logFile -Append | Out-Host }
    if ($stderr) { "[STDERR]" | Tee-Object -FilePath $logFile -Append; $stderr | Tee-Object -FilePath $logFile -Append | Out-Host }
  } else {
    "[ERROR] Failed to start python process" | Tee-Object -FilePath $logFile -Append | Out-Host
    $exitCode = 1
  }
} catch {
  "[RUN ERROR] $_" | Tee-Object -FilePath $logFile -Append | Out-Host
  $exitCode = 1
}

if ($exitCode -ne 0) {
  Write-Host "程序异常退出，退出码: $exitCode" -ForegroundColor Red
  Write-Host "查看日志: $logFile" -ForegroundColor Yellow
  Read-Host "按回车关闭窗口..." | Out-Null
}
