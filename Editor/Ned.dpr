program Ned;

uses
  System.StartUpCopy,
  FMX.Forms,
  Ned.Main in 'Ned.Main.pas' {Form1},
  Ned.NodeView in 'Ned.NodeView.pas' {NodeView: TFrame},
  Ned.Node in 'Ned.Node.pas' {Node: TFrame},
  Ned.Theme in 'Ned.Theme.pas',
  Ned.Node.Pin in 'Ned.Node.Pin.pas' {Pin: TFrame},
  Ned.Node.Connection in 'Ned.Node.Connection.pas',
  Ned.Utils in 'Ned.Utils.pas';

{$R *.res}

begin
  Application.Initialize;
  Application.CreateForm(TForm1, Form1);
  Application.Run;
end.
