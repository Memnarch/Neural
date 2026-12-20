program Ned;

uses
  System.StartUpCopy,
  FMX.Forms,
  Ned.Main in 'Ned.Main.pas' {NedMain},
  Ned.NodeView in 'Ned.NodeView.pas' {NodeView: TFrame},
  Ned.Node in 'Ned.Node.pas' {Node: TFrame},
  Ned.Theme in 'Ned.Theme.pas',
  Ned.Node.Pin in 'Ned.Node.Pin.pas' {Pin: TFrame},
  Ned.Node.Connection in 'Ned.Node.Connection.pas',
  Ned.Utils in 'Ned.Utils.pas',
  Ned.Project in 'Ned.Project.pas',
  Ned.Types in 'Ned.Types.pas',
  Ned.NodeView.Storage in 'Ned.NodeView.Storage.pas';

{$R *.res}

begin
  Application.Initialize;
  Application.CreateForm(TNedMain, NedMain);
  Application.Run;
end.
