# インストーラーを作って入れ、入れたアプリを --full-check で動かす。結果は full-check ディレクトリに置く。
# -Installed を付けると、作って入れる段を飛ばし、もう入っているアプリを確かめる。
# -BundledPython を付けると、同梱の AI 用の Python だけで、日本語の指示から動画を 1 本作らせる（--bundled-python）。
# アプリの場所は、-App で渡すか、インストーラーが残した登録から読む。入れる場所の決め方が変わっても、直さなくてよい。
param([switch]$Installed, [string]$App = "", [switch]$BundledPython)
$ErrorActionPreference = "Stop"

# Inno Setup は、AppId に _is1 を付けた名前で、入れた場所を登録する。管理者で入れると HKLM、利用者ごとなら HKCU に残る。
function Find-InstalledApp {
  $id = (Select-String -Path "installer/moviemaker.iss" -Pattern '^#define MyAppId "(\{[^}]+\})"').Matches[0].Groups[1].Value
  $places = @("HKCU:", "HKLM:" | ForEach-Object {
      (Get-ItemProperty -LiteralPath "$_\Software\Microsoft\Windows\CurrentVersion\Uninstall\${id}_is1" -ErrorAction SilentlyContinue).InstallLocation
    } | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ "MovieMaker.exe")) } | Select-Object -Unique)
  if ($places.Count -ne 1) { throw "Expected one installed MovieMaker, found $($places.Count): $($places -join ', '). Pass -App." }
  $places[0]
}

$out = Join-Path (Get-Location) "full-check"
New-Item -ItemType Directory -Force $out | Out-Null

if (-not $Installed -and -not $App) {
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
}
if (-not $App) { $App = Find-InstalledApp }
$exe = Join-Path $App "MovieMaker.exe"
if (-not (Test-Path $exe)) { throw "Installed EXE not found: $exe" }

$options = @('--full-check', "`"$out`"")
if ($BundledPython) {
  $options += '--bundled-python'
  # PC に入っている Python とツールに頼れないように、Windows の物だけを PATH に残し、AI 用の設定と検査用の設定を外す。
  $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\Wbem;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
  Get-ChildItem env: | Where-Object Name -Match '^(PYTHON|MOVIEMAKER_|HF_|LLM_HOME|TORCH_|QT_)' | ForEach-Object { Remove-Item "env:$($_.Name)" }
}
$run = Start-Process -FilePath $exe -ArgumentList $options -PassThru
# アプリは、これより 5 分早く自分で諦めて、理由を残す（moviemaker/full_check.py の whole_limit）。
# 動画 1 本の検査は、ワークフローの段の上限（55 分）より先に打ち切り、ログを残せるようにする。
$ended = $run.WaitForExit($(if ($BundledPython) { 2700000 } else { 4200000 }))
if (-not $ended) { taskkill.exe /T /F /PID $run.Id }  # アプリが動かしている AI 用の Python と ffmpeg も止める
# アプリだけが先に落ちていれば、同梱の Python が残る。部品のファイルを開いたままにさせない。
$left = @(Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith((Join-Path $App "ai-python"), "OrdinalIgnoreCase") })
if ($left) { Write-Host "Stopping $($left.Count) process(es) left by the app."; $left | Stop-Process -Force -ErrorAction SilentlyContinue }
$log = Join-Path $env:LOCALAPPDATA "MovieMaker\logs\moviemaker.log"
if (Test-Path $log) { Copy-Item $log $out; Get-Content $log -Tail 60 -Encoding utf8 }
if (Test-Path "$out\result.json") { Get-Content "$out\result.json" -Encoding utf8 }
if (Test-Path "$out\stuck.txt") { Get-Content "$out\stuck.txt" -Encoding utf8 }  # 画面が固まったときだけ残る
if (-not $ended) { throw "Full check timed out." }
if ($run.ExitCode -ne 0) { throw "Full check failed ($($run.ExitCode))." }
