; MovieMaker インストーラー (Inno Setup 6 用)
;
; 使い方:
;   PyInstaller のビルド成果物 (dist\MovieMaker\ 一式) がある状態で、
;   リポジトリのルートから次のようにコンパイルする。
;     ISCC.exe /DMyAppVersion=1.5.0 installer\moviemaker.iss
;   成果物は dist-installer\MovieMaker-Setup-<版>.exe になる。
;
; 版番号はワークフロー (release-windows.yml) がパッケージの
; __version__ を読んで /DMyAppVersion で渡すのが正本。
; 未指定のときの既定値は下の #ifndef 側で、版を上げたら
; ここも合わせて直すこと。
;
; PyInstaller の onedir 一式を Program Files に配置する。
; 同梱 ffmpeg (imageio-ffmpeg の静的バイナリ) は
; dist\MovieMaker\_internal\imageio_ffmpeg\binaries\ の中にあり、
; [Files] の再帰コピーでそのまま入る。find_ffmpeg() はパッケージ
; 相対でこの配置を探すため、フォルダ構成を変えてはいけない。
;
; 作業フォルダの注意: サーバはカレントディレクトリの下の
; moviemaker_outputs\ へ成果物を書く (server.py の OUT_DIR)。
; Program Files を作業フォルダにすると管理者権限が無い利用者は
; 書き出しに失敗するため、ショートカットと起動項目の作業
; フォルダはドキュメント側 ({userdocs}\MovieMaker) に向け、
; [Dirs] で先に作る。

; AI 用の Python の一式 (tools/build_ai_python.py が作る dist\ai-python) は、
; /DAiPython=<一式の絶対パス> を渡したときだけ {app}\ai-python へ入れる。
; 配布する物には必ず入れる (release-windows.yml)。画面だけを確かめる
; ワークフローは、時間を増やさないように渡さない。その場合のアプリは、
; 「AI の準備」で環境を作る。

; モデルの一式 (tools/build_models.py が置く dist\models) も、同じ理由で
; /DModels=<一式の絶対パス> を渡したときだけ {app}\models へ入れる。
; 配布する物に入れるかは、moviemaker\bundled_models.py の BUNDLE_MODELS で決める。
; 入れない版は、最初の作成のときに、アプリがモデルを取得する。

#define MyAppName "MovieMaker"
#ifndef MyAppVersion
  #define MyAppVersion "1.5.0"
#endif
#define MyAppPublisher "Maguro-JP"
#define MyAppExeName "MovieMaker.exe"
#define MyWorkDir "{userdocs}\MovieMaker"
#ifdef AiPython
  #if !FileExists(AddBackslash(AiPython) + "bundle.json")
    #error AiPython does not point at a finished bundle (bundle.json is missing).
  #endif
#endif
#ifdef Models
  #if !FileExists(AddBackslash(Models) + "sd-turbo\model_index.json")
    #error Models does not point at a finished set (sd-turbo\model_index.json is missing).
  #endif
#endif

[Setup]
AppId={{F0EFC81E-D9EA-4C56-B2D4-B523ED2A65A5}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\dist-installer
OutputBaseFilename=MovieMaker-Setup-{#MyAppVersion}
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
Compression=lzma2
SolidCompression=yes
; 同梱の一式 (約 1.1 GB) を、メモリー不足にならずに、2 つに分けて同時に圧縮する
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=2
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Dirs]
Name: "{#MyWorkDir}"

; 前の版の部品が残ると、2 つの版が混ざって動かない。一式は、入れる前に丸ごと消す。
[InstallDelete]
Type: filesandordirs; Name: "{app}\ai-python"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\ai-python"

[Files]
Source: "..\dist\MovieMaker\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
#ifdef AiPython
Source: "{#AiPython}\*"; DestDir: "{app}\ai-python"; Flags: ignoreversion recursesubdirs createallsubdirs

; 壊れていると分かった一式を、入れ直したあとはまた使えるように、入れた時刻を残す (moviemaker/bundled_ai.py)。
[INI]
Filename: "{app}\ai-python\installed.ini"; Section: "ai"; Key: "at"; String: "{code:InstalledAt}"
#endif
#ifdef Models
[InstallDelete]
Type: filesandordirs; Name: "{app}\models"

[Files]
Source: "{#Models}\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs

; 壊れていると分かった物を、入れ直したあとはまた使えるように、入れた時刻を残す (moviemaker/bundled_models.py)。
[INI]
Filename: "{app}\models\installed.ini"; Section: "models"; Key: "at"; String: "{code:InstalledAt}"

[UninstallDelete]
Type: files; Name: "{app}\models\installed.ini"
#endif

[Icons]
Name: "{autoprograms}\MovieMaker GPU Setup"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--ai-setup"; WorkingDir: "{#MyWorkDir}"
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{#MyWorkDir}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{#MyWorkDir}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{#MyWorkDir}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

#if Defined(AiPython) || Defined(Models)
[Code]
function InstalledAt(Param: String): String;
begin
  Result := GetDateTimeString('yyyymmddhhnnss', #0, #0);
end;
#endif
