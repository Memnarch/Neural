unit Ned.Node.Connection;

interface

uses
  Ned.Node,
  Ned.Node.Pin,
  FMX.Types,
  FMX.Objects,
  FMX.Controls;

type
  TNodeConnection = class
  private
    FFromNode: TNode;
    FFromPin: TPin;
    FToNode: TNode;
    FToPin: TPin;
    FWire: TPath;
    FParent: TControl;
  public
    constructor Create(AParent: TControl);
    destructor Destroy; override;
    procedure Update;
    property FromNode: TNode read FFromNode write FFromNode;
    property FromPin: TPin read FFromPin write FFromPin;
    property ToNode: TNode read FToNode write FToNode;
    property ToPin: TPin read FToPin write FToPin;
  end;

implementation

uses
  Ned.Utils,
  Ned.Theme;

{ TNodeConnection }

constructor TNodeConnection.Create(AParent: TControl);
begin
  inherited Create();
  FWire := TPath.Create(nil);
  FWire.HitTest := False;
  FWire.SendToBack;
  FWire.Stroke.Thickness := 2;
  FWire.Stroke.Color := TTheme.WireColor;
  FWire.Parent := AParent;
  FParent := AParent;
end;

destructor TNodeConnection.Destroy;
begin
  FWire.Free;
  inherited;
end;

procedure TNodeConnection.Update;
begin
  UpdateWire(FWire,FParent.ScreenToLocal(FFromPin.LocalToScreen(FFromPin.Center)), FParent.ScreenToLocal(FToPin.LocalToScreen(FToPin.Center)));
end;

end.
