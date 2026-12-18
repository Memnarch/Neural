program Ned;

uses
  System.StartUpCopy,
  FMX.Forms,
  Ned.Main in 'Ned.Main.pas' {Form1},
  Ned.NodeView in 'Ned.NodeView.pas' {NodeView: TFrame},
  Ned.Node in 'Ned.Node.pas' {Node: TFrame},
  Ned.Theme in 'Ned.Theme.pas';

{$R *.res}

begin
  Application.Initialize;
  Application.CreateForm(TForm1, Form1);
  Application.Run;
end.
