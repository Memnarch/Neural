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
  Ned.NodeView.Storage in 'Ned.NodeView.Storage.pas',
  Neural.Image in '..\Neural.Image.pas',
  Neural.Layers.Conv in '..\Neural.Layers.Conv.pas',
  Neural.Layers.Dense in '..\Neural.Layers.Dense.pas',
  Neural.Layers in '..\Neural.Layers.pas',
  Neural.Layers.Pooling in '..\Neural.Layers.Pooling.pas',
  Neural.Math in '..\Neural.Math.pas',
  Neural.Network in '..\Neural.Network.pas',
  Neural in '..\Neural.pas',
  Neural.Scheduler in '..\Neural.Scheduler.pas',
  Neural.Scheduler.Threaded in '..\Neural.Scheduler.Threaded.pas',
  Neural.Optimizer in '..\Neural.Optimizer.pas',
  Ned.Neural.Nodes in 'Ned.Neural.Nodes.pas',
  Ned.Neural.Types in 'Ned.Neural.Types.pas';

{$R *.res}

begin
  Application.Initialize;
  Application.CreateForm(TNedMain, NedMain);
  Application.Run;
end.
