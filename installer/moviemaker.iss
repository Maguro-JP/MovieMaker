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

#define MyAppName "MovieMaker"
#ifndef MyAppVersion
  #define MyAppVersion "1.5.0"
#endif
#define MyAppPublisher "Maguro-JP"
#define MyAppExeName "MovieMaker.exe"
#define MyWorkDir "{userdocs}\MovieMaker"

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

[Files]
Source: "..\dist\MovieMaker\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\MovieMaker GPU Setup"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--ai-setup"; WorkingDir: "{#MyWorkDir}"
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{#MyWorkDir}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{#MyWorkDir}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{#MyWorkDir}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
