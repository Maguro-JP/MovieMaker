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
; 先に自分用に入れた版が残っていれば、消し方を知らせる。その場所は管理者でなくても書き換えられるので、
; そこにあるアンインストーラーを、管理者の権限では動かさない。
;
; 1.5.46 までは管理者の許可で Program Files に入れていた。その版が残っていると、
; アイコンが 2 つ並び、古い方が開かれる。新しい版を置いて、起動できることを確かめてから、
; 前の版のアンインストーラーで片付ける。許可されなくても、新しい版は使える。
;
; 更新: 前の部品を控え ({app}\.mm-old) へ移してから置く。途中で止まったら、控えから前の版へ
; 戻す。先に消すと、空きの不足や中止のときに、前の版も新しい版も起動できなくなる。
; 新しい版が起動できないときも、同じ道で前の版へ戻す。アンインストールの登録とアイコンは、
; 起動を確かめたあとに書き換わるので、前の版のまま残る。
;
; デスクトップやスタートメニューの場所は、つながらない共有フォルダーや外したドライブを指していると
; 読めない。{autodesktop} などを各セクションに直接書くと、そこで導入が止まるので、[Code] の
; ShellPlace で読み、アイコンも [Code] で作る。読めなければ、アイコンを作らずに進める。
;
; 入れる先には、利用者の物があることがある (/DIR でモデルの置き場を選んだときなど)。動かす物と消す物は、
; インストーラーが置いた印のある物だけにする (下の Owned)。印の無い _internal と ai-python がある場所には入れない。
;
; 静かな導入 (/SILENT、/VERYSILENT) では、答える人がいないので、窓を出さずに記録 (/LOG) に書く。
;
; 同梱 ffmpeg (imageio-ffmpeg の静的バイナリ) は
; dist\MovieMaker\_internal\imageio_ffmpeg\binaries\ の中にあり、
; [Files] の再帰コピーでそのまま入る。find_ffmpeg() はパッケージ
; 相対でこの配置を探すため、フォルダ構成を変えてはいけない。
;
; 作業フォルダー: ここではドキュメントに何も作らない。フォルダーの保護や、つながっていない
; 共有フォルダーで書けない PC では、導入がそこで止まるため。保存の窓が開く場所は、
; アプリが画面を出したあとに、裏で、書ける所を選ぶ (moviemaker\save_location.py の start_folder)。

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
; 更新の間だけ使う控えと、消す途中の控えの名前。利用者の物と重ならず、パスを長くしない名前にする
#define OldName ".mm-old"
#define DoneName ".mm-end"
; 前の版が残ったときの、新しい版のアイコンの名前
#define MyOtherName "MovieMaker (新しい版)"
#define SetupIcon "MovieMaker GPU Setup"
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
; {autopf} と同じ場所。直接書くと、場所を読めない PC で、Setup が開く前に止まる
DefaultDirName={code:ProgramsPlace}\{#MyAppName}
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
Type: files; Name: "{app}\{#DoneName}{code:SetAside}"

[UninstallDelete]
; 利用者のフォルダーは書けるので、動かしている間に Python が控え (__pycache__) を足すことがある
Type: filesandordirs; Name: "{app}\_internal"
#ifdef AiPython
Type: filesandordirs; Name: "{app}\ai-python"
#endif
Type: filesandordirs; Name: "{app}\{#OldName}"
Type: filesandordirs; Name: "{app}\{#DoneName}"
; アイコンは [Code] の PutIcons が作る。ここの場所は、入れるときに決まり、アンインストールのときには読み直さない
Type: files; Name: "{code:ShellPlace|autodesktop}\{#MyAppName}.lnk"
Type: files; Name: "{code:ShellPlace|autodesktop}\{#MyOtherName}.lnk"
Type: files; Name: "{code:ShellPlace|autodesktop}\{#SetupIcon}.lnk"
Type: files; Name: "{code:ShellPlace|autoprograms}\{#MyAppName}.lnk"
Type: files; Name: "{code:ShellPlace|autoprograms}\{#MyOtherName}.lnk"
Type: files; Name: "{code:ShellPlace|autoprograms}\{#SetupIcon}.lnk"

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

[Registry]
; 何も書かない。部品を置き終えてから、アンインストールの登録を書き換えるまでの間に、起動を確かめるための行。
; ここでの中止は、置いた物を消して、前の版のまま終わる
Root: HKA; Subkey: "Software\{#MyAppPublisher}{code:CheckStart}"; Flags: dontcreatekey

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent; Check: Starts

[Code]
const
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#MyAppId}_is1';
  Parts = 8;
  Marker = '\_internal\moviemaker\generate_ai.py';

var
  Place: String;          { 入れる先。app の定数は、失敗して終わる所では使えないことがある }
  Installing: Boolean;    { 入れる処理が始まっている }
  Aside: Boolean;         { 前の部品を控えへ移してあり、まだ新しい版を置き終えていない }
  DesktopIcon: Boolean;
  Problem: String;        { 新しい版が起動できない理由。起動できれば空 }

function InstalledAt(Param: String): String;
begin
  Result := GetDateTimeString('yyyymmddhhnnss', #0, #0);
end;

{ アプリの部品。入れる先に利用者が置いた物を動かさないように、入れた物の名前だけを扱う。
  _internal は、MovieMaker.exe が残っていれば印が無くても自分の物と分かるので、先に移す。
  models は、利用者のモデルの置き場でもあり得るので、丸ごとは扱わない。印 (installed.ini) は、ほかの物を移し終えるまで残す }
function PartName(Index: Integer): String;
begin
  case Index of
    0: Result := '_internal';
    1: Result := 'MovieMaker.exe';
    2: Result := 'ai-python';
    3: Result := 'models\sd-turbo';
    4: Result := 'models\opus-mt-ja-en';
    5: Result := 'models\rife422lite.onnx';
    6: Result := 'models\realesr-general-x4v3.pth';
  else
    Result := 'models\installed.ini';
  end;
end;

function Exists(Path: String): Boolean;
begin
  Result := FileExists(Path) or DirExists(Path);
end;

{ Folder に、このアプリが入っているか。MovieMaker.exe はセキュリティーソフトに消されることがあるので、中の部品でも見分ける }
function AppIsIn(Folder: String): Boolean;
begin
  Result := FileExists(Folder + '\MovieMaker.exe') or FileExists(Folder + Marker);
end;

{ Folder の部品が、起動できる版としてそろっているか }
function Working(Folder: String): Boolean;
begin
  Result := FileExists(Folder + '\MovieMaker.exe') and FileExists(Folder + Marker);
end;

{ Folder にある部品が、インストーラーの置いた物か。同じ名前のフォルダーを、利用者が前から使っていることがある }
function Owned(Folder: String; Index: Integer): Boolean;
begin
  if not Exists(Folder + '\' + PartName(Index)) then
    Result := False
  else if Index < 2 then
    Result := AppIsIn(Folder)
  else if Index = 2 then
    Result := FileExists(Folder + '\ai-python\bundle.json') or FileExists(Folder + '\ai-python\installed.ini')
  else
    Result := FileExists(Folder + '\models\installed.ini');
end;

{ これから入れる物と名前が重なる、利用者かほかのアプリの物。無ければ空。混ぜると、どちらも壊れ、消すときに見分けられない }
function InTheWay(Folder: String): String;
#ifdef Models
var
  I: Integer;
#endif
begin
  Result := '';
  { 途中で止まった更新の跡なら、中の物はこのアプリの物 }
  if DirExists(Folder + '\{#OldName}') then
    Exit;
  if DirExists(Folder + '\_internal') and not AppIsIn(Folder) then
    Result := '_internal';
#ifdef AiPython
  if DirExists(Folder + '\ai-python') and not Owned(Folder, 2) then
    Result := 'ai-python';
#endif
#ifdef Models
  for I := 3 to 6 do
    if Exists(Folder + '\' + PartName(I)) and not Owned(Folder, I) and not AppIsIn(Folder) then
      Result := PartName(I);
#endif
end;

function InTheWayMessage(Folder: String): String;
begin
  Result := InTheWay(Folder);
  if Result <> '' then
    Result := 'この場所には、MovieMaker の物ではない「' + Result + '」があるため、入れられません。' + #13#10 +
      Folder + #13#10#13#10 +
      '中の物を守るため、何も変えていません。空のフォルダーなど、別の場所を選んでください。';
end;

{ 静かな導入では、答える人がいないので、窓を出さずに Default を答えにする }
function Ask(Text: String; Kind: TMsgBoxType; Buttons, Default: Integer): Integer;
begin
  Log(Text);
  if WizardSilent then
    Result := Default
  else
    Result := MsgBox(Text, Kind, Buttons);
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

{ 全員用に入れるときに、この人の分として前に入れた版が残っているか }
function OwnCopyLeft: Boolean;
begin
  Result := IsAdminInstallMode and RegKeyExists(HKCU, UninstallKey);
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
    Result := (FreeMB(WizardDirValue) >= {#NeedMB}) and (InTheWay(WizardDirValue) = '') and
      ((Former = '') or (CompareText(ExtractFileDrive(Former), ExtractFileDrive(WizardDirValue)) = 0));
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Text: String;
begin
  Result := True;
  if (CurPageID = wpSelectDir) and not WizardSilent then begin
    Text := InTheWayMessage(WizardDirValue);
    Result := Text = '';
    if not Result then
      MsgBox(Text, mbError, MB_OK);
  end;
end;

{ 空でない文を返すと、何も変えずに終わる。場所を聞く画面が出ない静かな導入でも、ここは通る }
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := InTheWayMessage(RemoveBackslashUnlessRoot(ExpandConstant('{app}')));
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  Result := MemoDirInfo + NewLine + NewLine +
    '作った動画、設定、取得したモデルは、そのまま残ります。';
  if FormerUninstaller <> '' then
    Result := Result + NewLine + NewLine +
      '前の版が別の場所に入っています。新しい版を入れたあとに片付けます。' + NewLine +
      '途中で、変更を許可するかを Windows が聞くので、「はい」を押してください。';
  if OwnCopyLeft then
    Result := Result + NewLine + NewLine +
      '自分用に入れた MovieMaker が残っています。先に Windows の「設定」の「アプリ」で消すと、アイコンが 2 つ並びません。';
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

{ プログラムを入れる場所。読めなければ、Windows の決まった場所にする }
function ProgramsPlace(Param: String): String;
begin
  try
    Result := ExpandConstant('{autopf}');
  except
    Log('Could not find {autopf}: ' + GetExceptionMessage);
    Result := GetEnv('USERPROFILE') + '\AppData\Local\Programs';
  end;
end;

{ Windows の場所（デスクトップなど）。つながらない共有フォルダーや外したドライブを指していると読めない。
  そのときは入れる先を返す。そこにアイコンは無いので、探しても消しても何も起きず、作る所 (PutIcon) は見分けられる }
function ShellPlace(Name: String): String;
begin
  try
    Result := ExpandConstant('{' + Name + '}');
  except
    Log('Could not find ' + Name + ': ' + GetExceptionMessage);
    Result := ExpandConstant('{app}');
  end;
end;

{ アイコンを消した利用者の所に、更新のたびに作り直さない }
procedure CheckDesktopIcon;
var
  Desktop: String;
begin
  if RegKeyExists(HKA, UninstallKey) then begin
    Desktop := ShellPlace('autodesktop');
    DesktopIcon := FileExists(Desktop + '\{#MyAppName}.lnk') or FileExists(Desktop + '\{#MyOtherName}.lnk');
  end else if FormerUninstaller <> '' then
    DesktopIcon := FileExists(ShellPlace('commondesktop') + '\{#MyAppName}.lnk')
  else
    DesktopIcon := True;
end;

procedure Remove(Path: String);
begin
  if DirExists(Path) then
    DelTree(Path, True, True, True)
  else
    DeleteFile(Path);
end;

function HasParts(Folder: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 0 to Parts - 1 do
    Result := Result or Owned(Folder, I);
end;

{ 前の版の部品を控えへ移す。1 つでも移せなければ False }
function MoveAside: Boolean;
var
  I: Integer;
begin
  Result := True;
  CreateDir(Place + '\{#OldName}');
  CreateDir(Place + '\{#OldName}\models');
  for I := 0 to Parts - 1 do
    if Owned(Place, I) then
      Result := RenameFile(Place + '\' + PartName(I), Place + '\{#OldName}\' + PartName(I)) and Result;
  { 利用者の物が残っていれば、消えない }
  RemoveDir(Place + '\{#OldName}\models');
  if DirExists(Place + '\{#OldName}\models') then
    RemoveDir(Place + '\models');
end;

{ 控えを戻す。控えが前の版としてそろっていれば、置きかけの新しい部品を消して入れ替える。
  そろっていない控えは、移す途中で止まった物か、消し残り。今ある部品は消さず、無い物だけを補う。
  戻し始めるのは、消す物を全部消せたあと。混ざった所で止まると、次に、どちらが前の版の物か見分けられない }
function BringBack: Boolean;
var
  I: Integer;
  Old: String;
  Whole: Boolean;
begin
  Result := True;
  Old := Place + '\{#OldName}\';
  Whole := Working(Place + '\{#OldName}');
  for I := 0 to Parts - 1 do
    if Exists(Old + PartName(I)) then begin
      if Whole then
        Remove(Place + '\' + PartName(I))
      { 印の無い消し残りを戻すと、新しい版に混ざる。モデルは印を最後に移すので、印が無くても戻す }
      else if Exists(Place + '\' + PartName(I)) or ((I < 3) and not Owned(Place + '\{#OldName}', I)) then
        Remove(Old + PartName(I));
      if Exists(Old + PartName(I)) and Exists(Place + '\' + PartName(I)) then
        Result := False;
    end;
  if not Result then
    Exit;
  if DirExists(Old + 'models') then
    CreateDir(Place + '\models');
  for I := 0 to Parts - 1 do
    if Exists(Old + PartName(I)) then
      Result := RenameFile(Old + PartName(I), Place + '\' + PartName(I)) and Result;
  RemoveDir(Old + 'models');
  RemoveDir(Place + '\{#OldName}');
  if Result and Whole then
    Log('Restored the former version.');
end;

procedure RestoreFormer;
var
  Turn: Integer;
begin
  Aside := False;
  { 閉じたばかりのアプリや、セキュリティーソフトの検査が、少しの間ファイルを離さないことがある }
  for Turn := 1 to 6 do begin
    if BringBack then
      Exit;
    Sleep(2000);
  end;
  Log('Could not restore the former version. It stays in {#OldName}.');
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

{ 前の版の部品の大きさ。同じ場所にある利用者の物（モデルなど）は数えない }
function PartsMB: Int64;
var
  I, Size: Integer;
begin
  Result := 0;
  for I := 0 to Parts - 1 do
    if Owned(Place, I) then
      if DirExists(Place + '\' + PartName(I)) then
        Result := Result + FolderSize(Place + '\' + PartName(I))
      else if FileSize(Place + '\' + PartName(I), Size) then
        Result := Result + Size;
  Result := Result div 1048576;
end;

{ 前の版の部品を控えへ移す。名前を付け替えるだけなので、すぐに終わる }
procedure MoveFormer;
var
  I, Turn: Integer;
  Free: Int64;
begin
  Place := RemoveBackslashUnlessRoot(ExpandConstant('{app}'));
  Remove(Place + '\{#DoneName}');
  { 前の更新が、電源が切れるなどで途中で止まっていれば、置きかけの物を捨てて、前の版に戻してから始める }
  if DirExists(Place + '\{#OldName}') then
    RestoreFormer;
  if not HasParts(Place) then
    Exit;
  { 前の版と新しい版の両方を置く空きが無く、前の版を消せば足りるときだけ、控えを取らずに先に消す。
    控えのために更新できなくなるのを避ける。消しても足りないときは、控えを取り、失敗したら前の版へ戻す }
  Free := FreeMB(Place);
  if (Free >= 0) and (Free < {#NeedMB}) and (Free + PartsMB >= {#NeedMB}) then begin
    Log('Not enough free space to keep the former version.');
    for I := 0 to Parts - 1 do
      if Owned(Place, I) then
        Remove(Place + '\' + PartName(I));
    RemoveDir(Place + '\models');
    Exit;
  end;
  repeat
    { 使われているファイルが、少し待つと離されることがある }
    for Turn := 1 to 6 do begin
      if MoveAside then begin
        Aside := True;
        Exit;
      end;
      RestoreFormer;
      Sleep(2000);
    end;
  until Ask('前の版のファイルが使われているため、入れ替えられません。' + #13#10 +
    'MovieMaker を閉じてから「再試行」を押してください。「キャンセル」を押すと、前の版のまま終わります。',
    mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY;
  Abort;
end;

{ この値は、アプリが動いているかを調べる所でも読まれる。移すのは、入れる処理の中の 1 回だけにする }
function SetAside(Param: String): String;
begin
  Result := '';
  if Installing then begin
    Installing := False;
    MoveFormer;
  end;
end;

{ Folder の版が起動できない理由。起動できれば空。アプリが、部品を全部読み込めるかを確かめて、理由をファイルに書く。
  返事が無いままの PC で導入が終わらなくならないように、アプリの側が時間を切る (moviemaker/startup.py) }
function StartProblem(Folder: String): String;
var
  Code: Integer;
  Answer: String;
  Lines: TArrayOfString;
begin
  Result := '';
  WizardForm.StatusLabel.Caption := '起動できることを確かめています...';
  Answer := ExpandConstant('{tmp}\installed-check.txt');
  if not Exec(Folder + '\MovieMaker.exe', '--installed-check "' + Answer + '"', Folder, SW_HIDE, ewWaitUntilTerminated, Code) then
    Result := SysErrorMessage(Code)
  else if Code <> 0 then
    if LoadStringsFromFile(Answer, Lines) and (GetArrayLength(Lines) > 0) then
      Result := Lines[0]
    else
      Result := Format('アプリが途中で終わりました（終了コード %d）。', [Code]);
end;

{ 起動できない版を開く所を、完了の画面に出さない }
function Starts: Boolean;
begin
  Result := Problem = '';
end;

procedure TellProblem(Back: Boolean);
var
  Text: String;
begin
  Log('The new version does not start.');
  if Back then
    Text := '新しい版は、この PC では起動できませんでした。前の版に戻します。'
  else
    Text := '新しい版を入れましたが、この PC では起動できませんでした。';
  Text := Text + #13#10 + '理由: ' + Problem + #13#10#13#10 +
    '次の順に試してください。' + #13#10 +
    '1. セキュリティーソフトの、止めたファイルの一覧に MovieMaker があれば、元に戻して許可する' + #13#10;
  if Back then
    Text := Text + '2. PC を再起動して、このインストーラーをもう一度開く' + #13#10#13#10
  else
    Text := Text + '2. PC を再起動して、MovieMaker を開く' + #13#10 +
      '3. 開けなければ、このインストーラーをもう一度開いて入れ直す' + #13#10#13#10;
  Text := Text + '会社や学校の PC では、許可されていないプログラムが止められることがあります。管理者に相談してください。' + #13#10 +
    '作った動画、設定、取得したモデルは消えません。';
  if not Back and (FormerUninstaller <> '') then
    Text := Text + #13#10 + '前の版は、消さずに残しています。';
  Ask(Text, mbError, MB_OK, IDOK);
end;

{ 新しい版が起動できなければ、使えていた前の版へ戻す。戻す版が無ければ、入れたまま先へ進む }
function CheckStart(Param: String): String;
var
  Back: Boolean;
begin
  Result := '';
  Problem := StartProblem(Place);
  if Problem = '' then
    Exit;
  Back := Aside and Working(Place + '\{#OldName}');
  { 前の版も起動できない PC で戻すと、いつまでも更新できない。
    聞けるのは、自分用に入れた版だけ。1.5.46 までは、答えずに画面を開き、閉じるまで待つことになる }
  if Back and not IsAdminInstallMode and RegKeyExists(HKCU, UninstallKey) then
    Back := StartProblem(Place + '\{#OldName}') = '';
  TellProblem(Back);
  if Back then
    Abort;
end;

{ 管理者の許可で入れた前の版を片付ける。利用者の物（動画、設定、モデル）は、前の版のアンインストーラーも消さない }
procedure RemoveFormer;
var
  Former: String;
  Code, Wait: Integer;
begin
  Former := FormerUninstaller;
  if Former = '' then
    Exit;
  WizardForm.StatusLabel.Caption := '前の版を片付けています...';
  { 利用者のフォルダーのプログラムを禁じた PC では、新しい版は起動できない。使える前の版まで失わせない }
  if Problem = '' then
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
    until Ask('新しい版は入りましたが、前の版を片付けられませんでした。' + #13#10 +
      '残っていると、アイコンが 2 つ並び、前の版を開いてしまうことがあります。作った動画、設定、取得したモデルは消えません。' + #13#10#13#10 +
      '「再試行」を押し、変更を許可するかを聞かれたら「はい」を押してください。' + #13#10 +
      '「キャンセル」を押すと、前の版を残します。新しい版のアイコンは「{#MyOtherName}」という名前になります。',
      mbConfirmation, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY;
end;

function PutIcon(Folder, Name, Parameters: String): Boolean;
begin
  Result := False;
  if Folder <> ExpandConstant('{app}') then
    try
      CreateShellLink(Folder + '\' + Name + '.lnk', '', Place + '\MovieMaker.exe', Parameters, Place, '', 0, SW_SHOWNORMAL);
      Result := True;
    except
      Log('Could not make an icon: ' + GetExceptionMessage);
    end;
end;

{ 前の版が残ったときは、どちらが新しいかを名前で見分けられるようにする }
procedure PutIcons;
var
  Programs, Desktop, Name, Other: String;
  Made: Boolean;
begin
  Name := '{#MyAppName}';
  Other := '{#MyOtherName}';
  if FormerUninstaller <> '' then begin
    Name := '{#MyOtherName}';
    Other := '{#MyAppName}';
  end;
  Programs := ShellPlace('autoprograms');
  Desktop := ShellPlace('autodesktop');
  Made := PutIcon(Programs, Name, '');
  if Made then
    DeleteFile(Programs + '\' + Other + '.lnk');
  PutIcon(Programs, '{#SetupIcon}', '--ai-setup');
  if DesktopIcon then
    if PutIcon(Desktop, Name, '') then begin
      DeleteFile(Desktop + '\' + Other + '.lnk');
      Made := True;
    end;
  if not Made then
    Ask('MovieMaker を入れましたが、この PC のデスクトップとスタートメニューに書き込めないため、アイコンを作れませんでした。' + #13#10 +
      '次のファイルを開くと、MovieMaker を使えます。' + #13#10#13#10 + Place + '\MovieMaker.exe',
      mbInformation, MB_OK, IDOK);
end;

{ 全員用に入れたあとも、自分用の版が残っていれば、消し方を知らせる }
procedure TellOwnCopy;
begin
  if OwnCopyLeft then
    Ask('全員用の MovieMaker を入れました。前に自分用に入れた MovieMaker も残っていて、同じ名前のアイコンが 2 つ並びます。' + #13#10#13#10 +
      'Windows の「設定」の「アプリ」で、使わない方の MovieMaker を消してください。' + #13#10 +
      '作った動画、設定、取得したモデルは消えません。',
      mbInformation, MB_OK, IDOK);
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
      if RenameFile(Place + '\{#OldName}', Place + '\{#DoneName}') then
        Remove(Place + '\{#DoneName}')
      else
        Remove(Place + '\{#OldName}');
    end;
    RemoveFormer;
    PutIcons;
    TellOwnCopy;
  end;
end;

{ 中止と失敗のときにも呼ばれる。Setup は、置いた物を消し終えている }
procedure DeinitializeSetup;
begin
  if Aside then
    RestoreFormer;
end;

{ 動いたままの Python や ffmpeg は消せずに残る。次に入れるときに自分の物と分かって片付けられるように、印を付け直す }
procedure MarkLeft(Folder, Mark: String);
begin
  if DirExists(Folder) and ForceDirectories(ExtractFileDir(Folder + Mark)) then
    SaveStringToFile(Folder + Mark, '', False);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then begin
    MarkLeft(ExpandConstant('{app}\_internal'), '\moviemaker\generate_ai.py');
#ifdef AiPython
    MarkLeft(ExpandConstant('{app}\ai-python'), '\installed.ini');
#endif
  end;
end;
