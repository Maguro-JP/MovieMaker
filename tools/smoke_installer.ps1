# -AiPython を付けると、AI 用の Python の一式が入ったインストーラーとして確かめる。
# 一式の場所を変え、書き込みを止めたうえで、部品を全部読み込ませる（tools/build_ai_python.py --check）。
# -Models を付けると、モデルの置き場に無い場所を指した PC で、入れた翻訳・補間・超解像のモデルを使うことを確かめる（tools/check_bundled_models.py）。
# 動画を 1 本作る検査は、tools/full_check.ps1 がする。
param([string]$ExistingInstaller = "", [switch]$AiPython, [switch]$Models)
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
if (-not $setup.WaitForExit(900000)) {
  Stop-Process -Id $setup.Id -Force -ErrorAction SilentlyContinue
  throw "Installer timed out."
}
if ($setup.ExitCode -ne 0) {
  if (Test-Path $log) { Get-Content $log -Tail 35 }
  throw "Installer failed with code $($setup.ExitCode)."
}
if ($AiPython) {
  $bundle = Join-Path $dir "ai-python"
  foreach ($name in "python.exe", "bundle.json", "installed.ini") {
    if (-not (Test-Path (Join-Path $bundle $name))) { throw "The installed AI bundle has no $name." }
  }
  # 全員用（/ALLUSERS）は Program Files に入り、利用者は書けない。書けないと動かない部品を、ここで見つける。
  # 読み取りの属性だけでは、フォルダーに新しいファイルを作れてしまうので、書く権限そのものを止める。
  icacls $bundle /deny "*S-1-1-0:(OI)(CI)(WD,AD)" /Q | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "icacls failed ($LASTEXITCODE)." }
  $writable = $true
  try { [IO.File]::WriteAllText((Join-Path $bundle "x.txt"), "x") } catch { $writable = $false }
  if ($writable) { throw "The bundle is still writable; the check would prove nothing." }
  python tools/build_ai_python.py --check $bundle
  if ($LASTEXITCODE -ne 0) { throw "The installed AI bundle does not work ($LASTEXITCODE)." }
}
# モデルを入れない設定で作ったのに入っていれば、画面の文と中身が食い違う
if (-not $Models -and (Test-Path (Join-Path $dir "models"))) { throw "The installer holds models although it should not." }
if ($Models) {
  python tools/check_bundled_models.py $dir
  if ($LASTEXITCODE -ne 0) { throw "The installed models do not work ($LASTEXITCODE)." }
}
$exe = Join-Path $dir "MovieMaker.exe"
if (-not (Test-Path $exe)) { throw "Installed EXE not found." }
$sourceIcon = (Resolve-Path "moviemaker/app-icon.png").Path
$installedIcon = Join-Path $dir "_internal\moviemaker\app-icon.png"
if (-not (Test-Path $installedIcon)) { throw "Installed app icon not found." }
if ((Get-FileHash $sourceIcon).Hash -ne (Get-FileHash $installedIcon).Hash) { throw "Installed app icon differs from the approved source." }
$test = Start-Process -FilePath $exe -ArgumentList "--smoke-test" -PassThru
if (-not $test.WaitForExit(90000)) {
  Stop-Process -Id $test.Id -Force -ErrorAction SilentlyContinue
  throw "Installed MovieMaker smoke test timed out."
}
if ($test.ExitCode -ne 0) { throw "Installed MovieMaker smoke test failed ($($test.ExitCode))." }
