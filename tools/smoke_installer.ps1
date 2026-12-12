param([string]$ExistingInstaller = "")
$ErrorActionPreference = "Stop"

if (-not $ExistingInstaller) {
  $iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
  if (-not (Test-Path $iscc)) {
    choco install innosetup -y --no-progress
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup installation failed ($LASTEXITCODE)." }
  }
  if (-not (Test-Path $iscc)) { throw "ISCC.exe not found." }
  $version = (Get-Content "VERSION" -Raw).Trim()
  & $iscc "/DMyAppVersion=$version" "installer\moviemaker.iss"
  if ($LASTEXITCODE -ne 0) { throw "Inno Setup build failed ($LASTEXITCODE)." }
  $ExistingInstaller = "dist-installer/MovieMaker-Setup-$version.exe"
}
$installer = (Resolve-Path $ExistingInstaller).Path
$dir = Join-Path $env:RUNNER_TEMP ("MovieMaker-install-" + [guid]::NewGuid().ToString("N"))
$log = Join-Path $env:RUNNER_TEMP "moviemaker-install.log"
$setup = Start-Process -FilePath $installer -ArgumentList @(
  '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/DIR=`"$dir`"", "/LOG=`"$log`""
) -PassThru
if (-not $setup.WaitForExit(120000)) {
  Stop-Process -Id $setup.Id -Force -ErrorAction SilentlyContinue
  throw "Installer timed out."
}
if ($setup.ExitCode -ne 0) {
  if (Test-Path $log) { Get-Content $log -Tail 35 }
  throw "Installer failed with code $($setup.ExitCode)."
}
$exe = Join-Path $dir "MovieMaker.exe"
if (-not (Test-Path $exe)) { throw "Installed EXE not found." }
$test = Start-Process -FilePath $exe -ArgumentList "--smoke-test" -PassThru
if (-not $test.WaitForExit(90000)) {
  Stop-Process -Id $test.Id -Force -ErrorAction SilentlyContinue
  throw "Installed MovieMaker smoke test timed out."
}
if ($test.ExitCode -ne 0) { throw "Installed MovieMaker smoke test failed ($($test.ExitCode))." }
