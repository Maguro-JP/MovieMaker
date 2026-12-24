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
; 入れる先は、利用者のフォルダーの中 (%LOCALAPPDATA%\Programs\MovieMaker)。
; 管理者の許可を求めると、会社や学校の PC、家族の PC の管理者でない利用者の所で、
; 導入が始まる前に止まるため。設定 (レジストリーの利用者の側)、AI の準備と記録
; (%LOCALAPPDATA%\MovieMaker)、作った動画、取得したモデルは、どれもこの外にあり、
; このスクリプトは触らない。
; 管理者が、PC の利用者全員のために入れるときだけ、コマンドで /ALLUSERS を渡す
; (Program Files に入る)。利用者のフォルダーのプログラムを禁じた PC のための道。
;
; 1.5.46 までは管理者の許可で Program Files に入れていた。その版が残っていると、
; アイコンが 2 つ並び、古い方が開かれる。新しい版を置いて、起動できることを確かめてから、
; 前の版のアンインストーラーで片付ける。許可されなくても、新しい版は使える。
;
; 更新: 前の部品を控え ({app}\.old) へ移してから置く。途中で止まったら、控えから前の版へ
; 戻す。先に消すと、空きの不足や中止のときに、前の版も新しい版も起動できなくなる。
;
; 同梱 ffmpeg (imageio-ffmpeg の静的バイナリ) は
; dist\MovieMaker\_internal\imageio_ffmpeg\binaries\ の中にあり、
; [Files] の再帰コピーでそのまま入る。find_ffmpeg() はパッケージ
; 相対でこの配置を探すため、フォルダ構成を変えてはいけない。
;
; 作業フォルダー: ここではドキュメントに何も作らない。フォルダーの保護や、つながっていない
; 共有フォルダーで書けない PC では、導入がそこで止まるため。保存の窓が開く場所は、
; アプリが起動のときに、書ける所を選ぶ (moviemaker\save_location.py の start_folder)。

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
#define MyAppId "{F0EFC81E-D9EA-4C56-B2D4-B523ED2A65A5}"
; 前の版が残ったときの、新しい版のアイコンの名前
#define MyOtherName "MovieMaker (新しい版)"
; 入れる物のおおよその大きさ (MB)。これより空きが少ないときだけ、入れる場所を聞く
#define NeedMB 500
#ifdef AiPython
  #if !FileExists(AddBackslash(AiPython) + "bundle.json")
    #error AiPython does not point at a finished bundle (bundle.json is missing).
  #endif
  #define NeedMB NeedMB + 1500
#endif
#ifdef Models
  #if !FileExists(AddBackslash(Models) + "sd-turbo\model_index.json")
    #error Models does not point at a finished set (sd-turbo\model_index.json is missing).
  #endif
  #define NeedMB NeedMB + 2000
#endif

[Setup]
AppId={{#MyAppId}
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
PrivilegesRequired=lowest
; dialog は付けない。付けると、利用者に「全員用か自分用か」を聞く窓が増える
PrivilegesRequiredOverridesAllowed=commandline
; 質問を減らす。言葉は Windows に合わせ、アイコンは必ず作り、場所は空きが足りないときだけ聞く
ShowLanguageDialog=no
; アプリを開いたままの更新。聞いてから閉じる。描いている途中の ffmpeg や AI の処理のように、
; 閉じる合図に答えない物も終わらせる。残ると、部品を入れ替えられない
CloseApplications=force
RestartApplications=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; 画面の部品 (Qt 6.12) が動くのは、Windows 10 の 1809 から
MinVersion=10.0.17763

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
japanese.ApplicationsFound=次のアプリが動いています。閉じてから入れます。保存していない編集があれば、「次へ」を押す前に、アプリで保存してください。

[InstallDelete]
; 前の版の部品が残ると、2 つの版が混ざって動かない。[InstallDelete] は、動いているアプリを閉じたあと、
; ファイルを置く前に処理されるので、ここで控えへ移す。BeforeInstall の中の失敗は、窓を出すだけで
; 先へ進むので使わない。{code:...} の中の失敗と中止は、導入を止めて、置いた物を消す
Type: files; Name: "{code:SetAside|{autodesktop}\{#MyOtherName}.lnk}"
Type: files; Name: "{autoprograms}\{#MyOtherName}.lnk"

[UninstallDelete]
; 利用者のフォルダーは書けるので、動かしている間に Python が控え (__pycache__) を足すことがある
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\ai-python"
Type: filesandordirs; Name: "{app}\.old"
Type: filesandordirs; Name: "{app}\.old-done"
Type: files; Name: "{autodesktop}\{#MyOtherName}.lnk"
Type: files; Name: "{autoprograms}\{#MyOtherName}.lnk"

[Files]
Source: "..\dist\MovieMaker\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
#ifdef AiPython
Source: "{#AiPython}\*"; DestDir: "{app}\ai-python"; Flags: ignoreversion recursesubdirs createallsubdirs

; 壊れていると分かった一式を、入れ直したあとはまた使えるように、入れた時刻を残す (moviemaker/bundled_ai.py)。
[INI]
Filename: "{app}\ai-python\installed.ini"; Section: "ai"; Key: "at"; String: "{code:InstalledAt}"
#endif
#ifdef Models
[Files]
Source: "{#Models}\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs

; 壊れていると分かった物を、入れ直したあとはまた使えるように、入れた時刻を残す (moviemaker/bundled_models.py)。
[INI]
Filename: "{app}\models\installed.ini"; Section: "models"; Key: "at"; String: "{code:InstalledAt}"

[UninstallDelete]
Type: files; Name: "{app}\models\installed.ini"
#endif

[Icons]
Name: "{autoprograms}\MovieMaker GPU Setup"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--ai-setup"; WorkingDir: "{app}"
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Check: WantsDesktopIcon

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#MyAppId}_is1';
  Parts = 4;

var
  Place: String;          { 入れる先。app の定数は、失敗して終わる所では使えないことがある }
  Installing: Boolean;    { 入れる処理が始まっている }
  Aside: Boolean;         { 前の部品を控えへ移してあり、まだ新しい版を置き終えていない }
  DesktopIcon: Boolean;

function InstalledAt(Param: String): String;
begin
  Result := GetDateTimeString('yyyymmddhhnnss', #0, #0);
end;

{ アプリの部品。入れる先に利用者が置いた物を動かさないように、入れた物の名前だけを扱う }
function PartName(Index: Integer): String;
begin
  case Index of
    0: Result := 'MovieMaker.exe';
    1: Result := '_internal';
    2: Result := 'ai-python';
  else
    Result := 'models';
  end;
end;

{ 1.5.46 までが、管理者の許可で入れた版のアンインストーラー。無ければ空 }
function FormerUninstaller: String;
var
  Command: String;
begin
  Result := '';
  if IsAdminInstallMode then
    Exit;
  if not RegQueryStringValue(HKLM64, UninstallKey, 'UninstallString', Command) then
    if not RegQueryStringValue(HKLM32, UninstallKey, 'UninstallString', Command) then
      Exit;
  Command := RemoveQuotes(Command);
  { 同じ場所に入れるときに動かすと、新しい版まで消える }
  if FileExists(Command) and (CompareText(ExtractFileDir(Command), RemoveBackslashUnlessRoot(WizardDirValue)) <> 0) then
    Result := Command;
end;

function FreeMB(Path: String): Int64;
var
  Free, Total: Int64;
begin
  { 数えられるのは、もうあるフォルダーだけ }
  while not DirExists(Path) and (ExtractFileDir(Path) <> Path) do
    Path := ExtractFileDir(Path);
  if GetSpaceOnDisk64(Path, Free, Total) then
    Result := Free div 1048576
  else
    Result := -1;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
var
  Former: String;
begin
  Result := False;
  if PageID = wpSelectDir then begin
    Former := FormerUninstaller;
    { 前の版を別のドライブに入れていた利用者には、黙って C ドライブに入れずに、場所を聞く }
    Result := (FreeMB(WizardDirValue) >= {#NeedMB}) and
      ((Former = '') or (CompareText(ExtractFileDrive(Former), ExtractFileDrive(WizardDirValue)) = 0));
  end;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  Result := MemoDirInfo + NewLine + NewLine +
    '作った動画、設定、取得したモデルは、そのまま残ります。';
  if FormerUninstaller <> '' then
    Result := Result + NewLine + NewLine +
      '前の版が別の場所に入っています。新しい版を入れたあとに片付けます。' + NewLine +
      '途中で、変更を許可するかを Windows が聞くので、「はい」を押してください。';
end;

{ 前の版は別の場所にあるので、入れるファイルの確認だけでは、開いたままでも見つからない }
procedure RegisterExtraCloseApplicationsResources;
var
  Former: String;
begin
  Former := FormerUninstaller;
  if Former <> '' then begin
    RegisterExtraCloseApplicationsResource(False, ExtractFilePath(Former) + 'MovieMaker.exe');
    RegisterExtraCloseApplicationsResource(False, ExtractFilePath(Former) + 'ai-python\python.exe');
  end;
end;

{ アイコンを消した利用者の所に、更新のたびに作り直さない }
function WantsDesktopIcon: Boolean;
begin
  Result := DesktopIcon;
end;

procedure CheckDesktopIcon;
begin
  if RegKeyExists(HKA, UninstallKey) then
    DesktopIcon := FileExists(ExpandConstant('{autodesktop}\{#MyAppName}.lnk')) or
      FileExists(ExpandConstant('{autodesktop}\{#MyOtherName}.lnk'))
  else if FormerUninstaller <> '' then
    DesktopIcon := FileExists(ExpandConstant('{commondesktop}\{#MyAppName}.lnk'))
  else
    DesktopIcon := True;
end;

function Exists(Path: String): Boolean;
begin
  Result := FileExists(Path) or DirExists(Path);
end;

procedure Remove(Path: String);
begin
  if DirExists(Path) then
    DelTree(Path, True, True, True)
  else
    DeleteFile(Path);
end;

function MoveParts(Source, Target: String): Boolean;
var
  I: Integer;
begin
  Result := True;
  for I := 0 to Parts - 1 do
    if Exists(Source + '\' + PartName(I)) then
      Result := RenameFile(Source + '\' + PartName(I), Target + '\' + PartName(I)) and Result;
end;

{ 置きかけの新しい部品を消して、控えの前の版を戻す }
procedure RestoreFormer;
var
  I: Integer;
begin
  for I := 0 to Parts - 1 do
    if Exists(Place + '\.old\' + PartName(I)) then
      Remove(Place + '\' + PartName(I));
  if MoveParts(Place + '\.old', Place) then begin
    RemoveDir(Place + '\.old');
    Log('Restored the former version.');
  end else
    Log('Could not restore the former version. It stays in .old.');
  Aside := False;
end;

function FolderSize(Path: String): Int64;
var
  Found: TFindRec;
begin
  Result := 0;
  if FindFirst(Path + '\*', Found) then
    try
      repeat
        if Found.Attributes and FILE_ATTRIBUTE_DIRECTORY = 0 then
          Result := Result + Int64(Found.SizeLow)
        else if (Found.Name <> '.') and (Found.Name <> '..') then
          Result := Result + FolderSize(Path + '\' + Found.Name);
      until not FindNext(Found);
    finally
      FindClose(Found);
    end;
end;

{ 前の版の部品を控えへ移す。名前を付け替えるだけなので、すぐに終わる }
procedure MoveFormer;
var
  I, Turn: Integer;
  Free: Int64;
begin
  Place := RemoveBackslashUnlessRoot(ExpandConstant('{app}'));
  Remove(Place + '\.old-done');
  { 前の更新が、電源が切れるなどで途中で止まっていれば、置きかけの物を捨てて、前の版に戻してから始める }
  if DirExists(Place + '\.old') then
    RestoreFormer;
  { 利用者が選んだ、別の物が入ったフォルダーを触らない }
  if not DirExists(Place + '\_internal') or
     not (FileExists(Place + '\MovieMaker.exe') or FileExists(Place + '\unins000.dat')) then
    Exit;
  { 前の版と新しい版の両方を置く空きが無ければ、控えを取らずに、先に消す。控えのために更新できなくなるのを避ける }
  Free := FreeMB(Place);
  if (Free >= 0) and (Free < FolderSize(Place) div 1048576 * 3 div 2 + 500) then begin
    Log('Not enough free space to keep the former version.');
    for I := 0 to Parts - 1 do
      Remove(Place + '\' + PartName(I));
    Exit;
  end;
  repeat
    { 閉じたばかりのアプリや、セキュリティーソフトの検査が、少しの間ファイルを離さないことがある }
    for Turn := 1 to 6 do begin
      CreateDir(Place + '\.old');
      if MoveParts(Place, Place + '\.old') then begin
        Aside := True;
        Exit;
      end;
      MoveParts(Place + '\.old', Place);
      RemoveDir(Place + '\.old');
      Sleep(2000);
    end;
  until SuppressibleMsgBox('前の版のファイルが使われているため、入れ替えられません。' + #13#10 +
    'MovieMaker を閉じてから「再試行」を押してください。「キャンセル」を押すと、前の版のまま終わります。',
    mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY;
  Abort;
end;

{ この値は、アプリが動いているかを調べる所でも読まれる。移すのは、入れる処理の中の 1 回だけにする }
function SetAside(Param: String): String;
begin
  Result := Param;
  if Installing then begin
    Installing := False;
    MoveFormer;
  end;
end;

{ 前の版が残ったとき、どちらが新しいかを名前で見分けられるようにする }
procedure RenameIcon(Folder: String);
begin
  RenameFile(Folder + '\{#MyAppName}.lnk', Folder + '\{#MyOtherName}.lnk');
end;

{ 管理者の許可で入れた前の版を片付ける。利用者の物（動画、設定、モデル）は、前の版のアンインストーラーも消さない }
procedure RemoveFormer;
var
  Former, Reason: String;
  Code, Wait: Integer;
begin
  Former := FormerUninstaller;
  if Former = '' then
    Exit;
  WizardForm.StatusLabel.Caption := '前の版を片付けています...';
  { 利用者のフォルダーのプログラムを禁じた PC では、新しい版は起動できない。使える前の版まで失わせない }
  Reason := '';
  if not Exec(Place + '\MovieMaker.exe', '--installed-check', Place, SW_HIDE, ewWaitUntilTerminated, Code) then
    Reason := SysErrorMessage(Code)
  else if Code <> 0 then
    Reason := '終了コード ' + IntToStr(Code);
  if Reason <> '' then begin
    Log(Format('The new version does not start (%d). Keeping the former one.', [Code]));
    SuppressibleMsgBox('新しい版を入れましたが、この PC では起動できませんでした。前の版は、消さずに残しています。' + #13#10 +
      '会社や学校の PC では、許可されていないプログラムが止められることがあります。管理者に相談してください。' + #13#10#13#10 +
      '理由: ' + Reason, mbError, MB_OK, IDOK);
  end else
    repeat
      if ShellExec('runas', Former, '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART', '', SW_SHOWNORMAL, ewWaitUntilTerminated, Code) then
        { アンインストーラーは、写しを動かして先に終わることがある }
        for Wait := 1 to 30 do begin
          if FormerUninstaller = '' then
            Break;
          Sleep(500);
        end;
      if FormerUninstaller = '' then begin
        Log('Removed the former version.');
        Exit;
      end;
      Log(Format('The former version is still there (%d).', [Code]));
    until SuppressibleMsgBox('新しい版は入りましたが、前の版を片付けられませんでした。' + #13#10 +
      '残っていると、アイコンが 2 つ並び、前の版を開いてしまうことがあります。作った動画、設定、取得したモデルは消えません。' + #13#10#13#10 +
      '「再試行」を押し、変更を許可するかを聞かれたら「はい」を押してください。' + #13#10 +
      '「キャンセル」を押すと、前の版を残します。新しい版のアイコンは「{#MyOtherName}」という名前になります。',
      mbConfirmation, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY;
  RenameIcon(ExpandConstant('{autodesktop}'));
  RenameIcon(ExpandConstant('{autoprograms}'));
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then begin
    CheckDesktopIcon;
    Installing := True;
  end else if CurStep = ssPostInstall then begin
    if Aside then begin
      { 名前を付け替えてから消す。消す途中で止まっても、次の更新が、前の版へ戻す控えと取り違えない }
      Aside := False;
      if RenameFile(Place + '\.old', Place + '\.old-done') then
        Remove(Place + '\.old-done')
      else
        Remove(Place + '\.old');
    end;
    RemoveFormer;
  end;
end;

procedure PutIconBack(Folder: String);
begin
  if FileExists(Place + '\MovieMaker.exe') and not FileExists(Folder + '\{#MyAppName}.lnk') then
    try
      CreateShellLink(Folder + '\{#MyAppName}.lnk', '', Place + '\MovieMaker.exe', '', Place, '', 0, SW_SHOWNORMAL);
    except
      Log('Could not put the icon back: ' + GetExceptionMessage);
    end;
end;

{ 中止と失敗のときにも呼ばれる。Setup は、作り直した途中のアイコンも消し終えている }
procedure DeinitializeSetup;
begin
  if Aside then begin
    RestoreFormer;
    PutIconBack(ExpandConstant('{autoprograms}'));
    if DesktopIcon then
      PutIconBack(ExpandConstant('{autodesktop}'));
  end;
end;
