unit Ned.Main;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants,
  FMX.Types, FMX.Controls, FMX.Forms, FMX.Graphics, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation,
  Ned.NodeView,
  Ned.NodeView.Storage, System.Actions, FMX.ActnList, FMX.Menus;

type
  TNedMain = class(TForm)
    StyleBook1: TStyleBook;
    MainMenu1: TMainMenu;
    MenuItem1: TMenuItem;
    MenuItem2: TMenuItem;
    MenuItem3: TMenuItem;
    MenuItem4: TMenuItem;
    MenuItem5: TMenuItem;
    ActionList1: TActionList;
    actOpen: TAction;
    actSave: TAction;
    actSaveAs: TAction;
    odOpen: TOpenDialog;
    sdSave: TSaveDialog;
    actNew: TAction;
    MenuItem6: TMenuItem;
    procedure FormClose(Sender: TObject; var Action: TCloseAction);
    procedure actSaveExecute(Sender: TObject);
    procedure actOpenExecute(Sender: TObject);
    procedure actSaveAsExecute(Sender: TObject);
    procedure actNewExecute(Sender: TObject);
    procedure MenuItem5Click(Sender: TObject);
  private
    { Private declarations }
    FView: TNodeView;
    FCurrentFile: string;
    function CreateStorage: TNodeViewStorage;
    procedure SaveToFile(const AFile: string);
    procedure LoadFromFile(const AFile: string);
  public
    { Public declarations }
    constructor Create(Owner: TComponent); override;
  end;

var
  NedMain: TNedMain;

implementation

uses
  Ned.Project,
  Ned.Node,
  Ned.Types,
  System.IOUtils;

{$R *.fmx}

const
  CAutoSave = 'AutoSave.npf';

{ TForm1 }

procedure TNedMain.actNewExecute(Sender: TObject);
begin
  FView.Clear;
end;

procedure TNedMain.actOpenExecute(Sender: TObject);
begin
  if odOpen.Execute then
  begin
    FCurrentFile := odOpen.FileName;
    LoadFromFile(FCurrentFile);
  end;
end;

procedure TNedMain.actSaveAsExecute(Sender: TObject);
begin
  if sdSave.Execute then
  begin
    FCurrentFile := sdSave.FileName;
    SaveToFile(FCurrentFile);
  end;
end;

procedure TNedMain.actSaveExecute(Sender: TObject);
begin
  if FCurrentFile = '' then
    actSaveAs.Execute
  else
  SaveToFile(FCurrentFile);
end;

constructor TNedMain.Create(Owner: TComponent);
begin
  inherited;
  FView := TNodeView.Create(Self);
  FView.Align := TAlignLayout.Client;
  FView.Parent := Self;
  if TFile.Exists(CAutoSave) then
    LoadFromFile(CAutoSave);
end;

function TNedMain.CreateStorage: TNodeViewStorage;
begin
  Result := TNodeViewStorage.Create();
  Result.RegisterClass(TNode, TNodeData);
end;

procedure TNedMain.FormClose(Sender: TObject; var Action: TCloseAction);
begin
  SaveToFile(CAutoSave);
end;

procedure TNedMain.LoadFromFile(const AFile: string);
var
  LProject: TNedProject;
  LStorage: TNodeViewStorage;
begin
  LProject := TNedProject.Create();
  LStorage := CreateStorage();
  try
    LProject.LoadFromFile(AFile);
    LStorage.LoadView(FView, LProject);
  finally
    LProject.Free;
    LStorage.Free;
  end;
end;

procedure TNedMain.MenuItem5Click(Sender: TObject);
begin
  Self.Close;
end;

procedure TNedMain.SaveToFile(const AFile: string);
var
  LProject: TNedProject;
  LStorage: TNodeViewStorage;
begin
  LProject := TNedProject.Create();
  LStorage := CreateStorage();
  try
    LStorage.SaveView(FView, LProject);
    LProject.SaveToFile(AFile);
  finally
    LProject.Free;
    LStorage.Free;
  end;
end;

end.
