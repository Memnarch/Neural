unit Ned.Main;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants,
  FMX.Types, FMX.Controls, FMX.Forms, FMX.Graphics, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation,
  Ned.NodeView,
  Ned.NodeView.Storage;

type
  TNedMain = class(TForm)
    StyleBook1: TStyleBook;
    procedure FormClose(Sender: TObject; var Action: TCloseAction);
  private
    { Private declarations }
    FView: TNodeView;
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
