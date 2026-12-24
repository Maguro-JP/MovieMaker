# 作ったインストーラーで、利用者の PC で起きる入れ替えを通す（tools/full_check.ps1 が作って入れたあとに動かす）。
# 1. アプリを開いたままの更新  2. 途中で止まった更新の控えからの更新  3. 消したあとに利用者の物が残ること
# 4. 管理者の許可で入れた前の版からの更新（片付けられなかったときと、その次の更新も）
# 5. 名前に日本語と空白があり、管理者でなく、ドキュメントに書けない利用者での導入
# 許可の窓（UAC）で「いいえ」を押す所は、検査の PC では窓が出ないので、確かめられない。
$ErrorActionPreference = "Stop"
$version = (Get-Content "VERSION" -Raw).Trim()
$installer = (Resolve-Path "dist-installer/MovieMaker-Setup-$version.exe").Path
$key = "Software\Microsoft\Windows\CurrentVersion\Uninstall\{F0EFC81E-D9EA-4C56-B2D4-B523ED2A65A5}_is1"
$place = Join-Path $env:LOCALAPPDATA "Programs\MovieMaker"
$app = Join-Path $place "MovieMaker.exe"
$log = Join-Path $env:RUNNER_TEMP "moviemaker-update.log"
$quiet = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART')

function Wait-Ended($process, $what, $seconds = 300) {
  $null = $process.Handle  # 先に読んでおかないと、終わったあとに終了コードを読めない
  if (-not $process.WaitForExit($seconds * 1000)) {
    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    throw "$what timed out."
  }
  if ($process.ExitCode -ne 0) {
    if (Test-Path $log) { Get-Content $log -Tail 40 }
    throw "$what failed ($($process.ExitCode))."
  }
}
function Install($path) { Wait-Ended (Start-Process $path -ArgumentList ($quiet + "/LOG=`"$log`"") -PassThru) (Split-Path $path -Leaf) }
function Open-App($path) {
  $opened = Start-Process $path -PassThru
  Start-Sleep -Seconds 10
  if ($opened.HasExited) { throw "The app did not stay open: $path" }
  return $opened
}
function Assert($condition, $message) {
  if (-not $condition) {
    if (Test-Path $log) { Get-Content $log -Tail 40 }
    throw $message
  }
  Write-Host "OK: $message"
}

# 利用者の物の代わり。どの段のあとにも残っていること
$kept = Join-Path $env:LOCALAPPDATA "MovieMaker\videos\installer-check.mp4"
New-Item -ItemType Directory -Force (Split-Path $kept) | Out-Null
Set-Content $kept "movie"
New-Item -Force "HKCU:\Software\Maguro-JP\MovieMaker\installer-check" | Out-Null
# 入れる先が、利用者のモデルの置き場でもある PC（/DIR で選べる）
$model = Join-Path $place "models\hub\installer-check.safetensors"
New-Item -ItemType Directory -Force (Split-Path $model) | Out-Null
Set-Content $model "model"
function Assert-Kept {
  Assert ((Test-Path $kept) -and (Test-Path "HKCU:\Software\Maguro-JP\MovieMaker\installer-check")) "The videos and the settings are kept."
  Assert (Test-Path $model) "The models of the user beside the app are kept."
}
function Get-Icons {
  @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("CommonDesktopDirectory")) |
    ForEach-Object { Get-ChildItem $_ -Filter "MovieMaker*.lnk" }
}

Assert (Test-Path $app) "The app is installed for this user."
$stale = Join-Path $place "_internal\from-the-former-version.txt"
Set-Content $stale "old"
$opened = Open-App $app
Install $installer
Assert $opened.HasExited "The update closed the open app."
Assert (-not (Test-Path $stale)) "No part of the former version is left."
Assert (-not (Test-Path (Join-Path $place ".mm-*"))) "The spare copy is removed."
Assert-Kept

# 前の更新が、部品を控えへ移したあとで止まった形（電源が切れたとき）
$old = Join-Path $place ".mm-old"
New-Item -ItemType Directory $old | Out-Null
foreach ($part in "MovieMaker.exe", "_internal") { Move-Item (Join-Path $place $part) $old }
Set-Content (Join-Path $old "_internal\from-the-former-version.txt") "old"
New-Item -ItemType Directory (Join-Path $place "_internal") | Out-Null
$half = Join-Path $place "_internal\half-placed.txt"
Set-Content $half "new"
Install $installer
Assert ((Get-Content $log -Raw).Contains("Restored the former version.")) "The interrupted update is undone first."
Assert (-not ((Test-Path $stale) -or (Test-Path $half) -or (Test-Path $old))) "Nothing of the interrupted update is left."
Wait-Ended (Start-Process $app -ArgumentList "--installed-check" -PassThru) "The app after the interrupted update"
Assert-Kept

Wait-Ended (Start-Process (Join-Path $place "unins000.exe") -ArgumentList $quiet -PassThru) "The uninstaller"
Assert (-not (Test-Path $app)) "The app is uninstalled."
Assert-Kept

# 本物の、管理者の許可で入れる版。中身が変わらないように、公開済みの版を名指しする
$former = Join-Path $env:RUNNER_TEMP "former.exe"
Invoke-WebRequest "https://github.com/Maguro-JP/MovieMaker/releases/download/v1.5.43/MovieMaker-Setup-1.5.43.exe" -OutFile $former
Install $former
$formerApp = Join-Path $env:ProgramFiles "MovieMaker\MovieMaker.exe"
Assert (Test-Path $formerApp) "The former version is in Program Files."

# 前の版を片付けられないとき（許可を断られた PC の代わりに、失敗する物をアンインストーラーの場所に置く）
$uninstaller = Join-Path $env:ProgramFiles "MovieMaker\unins000.exe"
$spare = Join-Path $env:RUNNER_TEMP "unins000.exe"
Move-Item $uninstaller $spare
Copy-Item "$env:SystemRoot\System32\where.exe" $uninstaller
Install $installer
Assert ((Test-Path $app) -and (Test-Path $formerApp)) "The new version is installed although the former one stays."
$names = @(Get-Icons | ForEach-Object Name)
Assert (($names.Count -eq 2) -and ($names -contains "MovieMaker (新しい版).lnk") -and ($names -contains "MovieMaker.lnk")) "The icons tell the two versions apart: $names"
Remove-Item $uninstaller
Move-Item $spare $uninstaller

$opened = Open-App $formerApp
Install $installer
Assert $opened.HasExited "The update closed the former version."
Assert (Test-Path $app) "The new version is installed for this user."
Assert (-not (Test-Path $formerApp)) "The former version is removed."
Assert (-not (Test-Path "HKLM:\$key")) "Only one version is in the list of apps."
$icons = @(Get-Icons)
Assert (($icons.Count -eq 1) -and ($icons[0].Name -eq "MovieMaker.lnk")) "Only one icon is on the desktop, with the usual name."
Assert ((New-Object -ComObject WScript.Shell).CreateShortcut($icons[0].FullName).TargetPath -eq $app) "The icon opens the new version."
Assert-Kept

$name = "山田 太郎"
$password = ConvertTo-SecureString ("Aa1!" + [guid]::NewGuid().ToString("N")) -AsPlainText -Force
New-LocalUser $name -Password $password | Out-Null
Add-LocalGroupMember -SID "S-1-5-32-545" -Member $name
$login = New-Object System.Management.Automation.PSCredential("$env:COMPUTERNAME\$name", $password)
$shared = Join-Path $env:PUBLIC "moviemaker-check"
New-Item -ItemType Directory -Force $shared | Out-Null
Copy-Item $installer $shared
$as = @{ Credential = $login; LoadUserProfile = $true; UseNewEnvironment = $true; WorkingDirectory = $shared; PassThru = $true }
Wait-Ended (Start-Process "$env:SystemRoot\System32\cmd.exe" -ArgumentList "/c exit 0" @as) "The first login"  # 利用者のフォルダーを作らせる
$sid = (Get-LocalUser $name).SID.Value
$userHome = (Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$sid").ProfileImagePath
$documents = Join-Path $userHome "Documents"
New-Item -ItemType Directory -Force $documents | Out-Null
icacls $documents /deny "*${sid}:(OI)(CI)(WD,AD)" /Q | Out-Null
if ($LASTEXITCODE -ne 0) { throw "icacls failed ($LASTEXITCODE)." }
Wait-Ended (Start-Process (Join-Path $shared (Split-Path $installer -Leaf)) -ArgumentList $quiet @as) "The installer of a standard user"
$app = Join-Path $userHome "AppData\Local\Programs\MovieMaker\MovieMaker.exe"
Assert (Test-Path $app) "A standard user can install without an administrator: $app"
Wait-Ended (Start-Process $app -ArgumentList "--installed-check" @as) "The app of a standard user"
Write-Host "OK: The app of a standard user starts."
