#ifndef MyAppVersion
  #error MyAppVersion must be supplied by the build.
#endif

[Setup]
AppId=Maguro-JP.MovieMaker
AppName=MovieMaker
AppVersion={#MyAppVersion}
AppPublisher=Maguro-JP
DefaultDirName={localappdata}\Programs\MovieMaker
DefaultGroupName=MovieMaker
PrivilegesRequired=lowest
OutputDir=..\dist-installer
OutputBaseFilename=MovieMaker-Setup-{#MyAppVersion}
UninstallDisplayIcon={app}\MovieMaker.exe
Compression=lzma2
SolidCompression=yes

[Dirs]
Name: "{localappdata}\MovieMaker"; Flags: uninsneveruninstall

[Files]
Source: "..\dist\MovieMaker\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Icons]
Name: "{group}\MovieMaker"; Filename: "{app}\MovieMaker.exe"; WorkingDir: "{localappdata}\MovieMaker"
Name: "{autodesktop}\MovieMaker"; Filename: "{app}\MovieMaker.exe"; WorkingDir: "{localappdata}\MovieMaker"; Tasks: desktopicon
