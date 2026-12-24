# インストーラーを作って入れ、入れたアプリを --full-check で動かす。結果は full-check ディレクトリに置く。
$ErrorActionPreference = "Stop"
$out = Join-Path (Get-Location) "full-check"
New-Item -ItemType Directory -Force $out | Out-Null

$iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) {
  choco install innosetup -y --no-progress
  if ($LASTEXITCODE -ne 0) { throw "Inno Setup installation failed ($LASTEXITCODE)." }
}
$version = (Get-Content "VERSION" -Raw).Trim()
& $iscc "/Q" "/DMyAppVersion=$version" "installer\moviemaker.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup build failed ($LASTEXITCODE)." }

# 場所を指定せず、利用者と同じ既定の場所に入れる。
$setup = Start-Process -FilePath (Resolve-Path "dist-installer/MovieMaker-Setup-$version.exe").Path -ArgumentList @(
  '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=`"$out\install.log`"") -PassThru
if (-not $setup.WaitForExit(300000)) { throw "Installer timed out." }
if ($setup.ExitCode -ne 0) { throw "Installer failed with code $($setup.ExitCode)." }
$exe = Join-Path $env:LOCALAPPDATA "Programs\MovieMaker\MovieMaker.exe"
if (-not (Test-Path $exe)) { throw "Installed EXE not found: $exe" }

$run = Start-Process -FilePath $exe -ArgumentList @('--full-check', "`"$out`"") -PassThru
$ended = $run.WaitForExit(3600000)
if (-not $ended) { Stop-Process -Id $run.Id -Force -ErrorAction SilentlyContinue }
$log = Join-Path $env:LOCALAPPDATA "MovieMaker\logs\moviemaker.log"
if (Test-Path $log) { Copy-Item $log $out; Get-Content $log -Tail 60 -Encoding utf8 }
if (Test-Path "$out\result.json") { Get-Content "$out\result.json" -Encoding utf8 }
if (-not $ended) { throw "Full check timed out." }
if ($run.ExitCode -ne 0) { throw "Full check failed ($($run.ExitCode))." }
