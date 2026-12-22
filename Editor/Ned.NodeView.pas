unit Ned.NodeView;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation,
  Ned.Node,
  Spring.Collections, FMX.Menus, System.Actions, FMX.ActnList, FMX.Layouts,
  FMX.Objects,
  Ned.Node.Pin,
  Ned.Node.Connection, FMX.ExtCtrls;

type
  TDragKind = (dkSelect, dkMove, dkWire, dkNode);

  TNodeView = class(TFrame)
    NodeMenu: TPopupMenu;
    ActionList1: TActionList;
    actDelete: TAction;
    Layout: TLayout;
    pbGrid: TPaintBox;
    procedure actDeleteExecute(Sender: TObject);
    procedure FrameMouseDown(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure FrameMouseLeave(Sender: TObject);
    procedure FrameMouseUp(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure FrameMouseMove(Sender: TObject; Shift: TShiftState; X, Y: Single);
    procedure FrameMouseWheel(Sender: TObject; Shift: TShiftState;
      WheelDelta: Integer; var Handled: Boolean);
    procedure pbGridPaint(Sender: TObject; Canvas: TCanvas);
  private
    { Private declarations }
    FNodes: IList<TNode>;
    FDragging: Boolean;
    FDragKind: TDragKind;
    FMouseStart: TPointF;
    FLayoutStart: TPointF;
    FSelectionRectangle: TRectangle;
    FSelection: IList<TNode>;
    FLiveWire: TPath;
    FFromNode: TNode;
    FFromPin: TPin;
    FLiveWireStart: TPointF;
    FConnections: IList<TNodeConnection>;
    FConnectionsByNode: IMultiMap<TNode, TNodeConnection>;
    FNodeClasses: IList<TNodeClass>;
    FAutoConnectNode: Boolean;
    procedure HandleNodeMouseDown(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure HandeNodesChanged(Sender: TObject; const Item: TNode; Action: TCollectionChangedAction);
    procedure HandeSelectionChanged(Sender: TObject; const Item: TNode; Action: TCollectionChangedAction);
    procedure ApplySelection(AScreenBounds: TRectF);
    procedure HandlePinPressed(ANode: TNode; APin: TPin);
    procedure UpdateWire(APath: TPath; AStart, AEnd: TPointF);
    function TryGetPinAt(APoint: TPointF; out APin: TPin; out ANode: TNode): Boolean;
    function NodeHasConnection(AFrom: TNode; AToPin: TPin): Boolean;
    procedure UpdateAllConnections;
    function GetConnections: IReadOnlyCollection<TNodeConnection>;
    function GetNodes: IReadOnlyCollection<TNode>;
    function GetConnectionsByNode(ANode: TNode): IReadOnlyCollection<TNodeConnection>;
    procedure HandleAddNode(Sender: TObject);
    procedure ShowNodeMenu(X, Y: Single);
  public
    constructor Create(Owner: TComponent); override;
    destructor Destroy; override;
    { Public declarations }
    procedure AddNode(ANode: TNode);
    procedure AddNodeAtCursor(ANode: TNode);
    procedure DeleteNode(ANode: TNode);
    procedure Connect(AFromPin, AToPin: TPin);
    procedure Clear;
    procedure RegisterNodeClass(const ATitle: string; AClass: TNodeClass);
    property Selection: IList<TNode> read FSelection;
    property Nodes: IReadOnlyCollection<TNode> read GetNodes;
    property Connections: IReadOnlyCollection<TNodeConnection> read GetConnections;
    property CoonnectionsByNode[ANode: TNode]: IReadOnlyCollection<TNodeConnection> read GetConnectionsByNode;
  end;

implementation

uses
  FMX.Platform,
  System.Math,
  Ned.Theme;

{$R *.fmx}

{ TNodeView }

procedure TNodeView.actDeleteExecute(Sender: TObject);
var
  LNode: TNode;
begin
  for LNode in FSelection.ToArray() do
    DeleteNode(LNode);
end;

procedure TNodeView.AddNode(ANode: TNode);
begin
  FNodes.Add(ANode);
  ANode.Parent := Layout;
end;

procedure TNodeView.AddNodeAtCursor(ANode: TNode);
var
  LService: IFMXMouseService;
begin
  if TPlatformServices.Current.SupportsPlatformService(IFMXMouseService, LService) then
    ANode.Position.Point := Layout.ScreenToLocal(LService.GetMousePos());
  AddNode(ANode);
end;

procedure TNodeView.ApplySelection(AScreenBounds: TRectF);
var
  LNode: TNode;
  LRect: TRectF;
begin
  FSelection.Clear();
  LRect.TopLeft := Layout.ScreenToLocal(AScreenBounds.TopLeft);
  LRect.BottomRight := Layout.ScreenToLocal(AScreenBounds.BottomRight);
  for LNode in FNodes do
  begin
    if LRect.IntersectsWith(LNode.BoundsRect) then
      FSelection.Add(LNode);
  end;
end;

procedure TNodeView.Clear;
begin
  FConnections.Clear;
  FNodes.Clear;
end;

procedure TNodeView.Connect(AFromPin, AToPin: TPin);
var
  LConnection: TNodeConnection;
  LFrom, LTo: TPin;
begin
  LConnection := TNodeConnection.Create(Layout);
  //ensure we always connect from output to input
  case AFromPin.Direction of
    pdOutput:
    begin
      LFrom := AFromPin;
      LTo := AToPin;
    end;
    pdInput:
    begin
      LFrom := AToPin;
      LTo := AFromPin;
    end;
  end;

  LConnection.FromNode := LFrom.Owner as TNode;
  LConnection.FromPin := LFrom;
  LConnection.ToNode := LTo.Owner as TNode;
  LConnection.ToPin := LTo;
  FConnections.Add(LConnection);
  FConnectionsByNode.Add(LConnection.FromNode, LConnection);
  FConnectionsByNode.Add(LConnection.ToNode, LConnection);
  LConnection.Update;
end;

constructor TNodeView.Create(Owner: TComponent);
begin
  inherited;
  FNodes := TCollections.CreateObjectList<TNode>();
  FNodes.OnChanged.Add(HandeNodesChanged);
  FNodeClasses := TCollections.CreateList<TNodeClass>;
  FSelection := TCollections.CreateObjectList<TNode>(False);
  FSelection.OnChanged.Add(HandeSelectionChanged);

  FConnections := TCollections.CreateObjectList<TNodeConnection>();
  FConnectionsByNode := TCollections.CreateMultiMap<TNode, TNodeConnection>;

  FSelectionRectangle := TRectangle.Create(Self);
  FSelectionRectangle.Fill.Color := TTheme.GetSelectionColor(Self);
  FSelectionRectangle.Stroke.Color := TTheme.GetSelectionColor(Self);
  FSelectionRectangle.Visible := False;
  FSelectionRectangle.HitTest := False;
  FSelectionRectangle.StyleName := 'selection';
  FSelectionRectangle.Parent := Self;

  FLiveWire := TPath.Create(Self);
  FLiveWire.Visible := False;
  FLiveWire.HitTest := False;
  FLiveWire.Stroke.Thickness := 2;
  FLiveWire.Stroke.Color := TTheme.WireColor;
  FLiveWire.SendToBack;
  FLiveWire.Parent := Layout;
end;

procedure TNodeView.DeleteNode(ANode: TNode);
var
  LConnections: TArray<TNodeConnection>;
  LConnection: TNodeConnection;
begin
  LConnections := FConnectionsByNode[ANode].ToArray;
  for LConnection in LConnections do
  begin
    FConnectionsByNode.Remove(LConnection.FromNode, LConnection);
    FConnectionsByNode.Remove(LConnection.ToNode, LConnection);
  end;
  FConnections.RemoveRange(LConnections);
  FNodes.Remove(ANode);
end;

destructor TNodeView.Destroy;
begin
  FConnectionsByNode.Clear;
  FConnections.Clear;
  FSelection.Clear;
  FNodes.Clear;
  inherited;
end;

procedure TNodeView.FrameMouseDown(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
begin
  FDragging := True;
  FMouseStart := Pointf(X, Y);
  FLayoutStart := Layout.Position.Point;
  Root.Captured := Self;
  case Button of
    TMouseButton.mbLeft:
    begin
      FDragKind := dkSelect;
      Selection.Clear;
    end;
    TMouseButton.mbRight: FDragKind := dkMove;
  end;

end;

procedure TNodeView.FrameMouseLeave(Sender: TObject);
begin
  if FDragKind = dkMove then
  begin
    FDragging := False;
    Root.Captured := nil;
  end;
end;

procedure TNodeView.FrameMouseMove(Sender: TObject; Shift: TShiftState; X,
  Y: Single);
var
  LWidth, LHeight, LX, LY: Single;
  LDiff: TPointF;
  LNode: TNode;
begin
  if FDragging then
  begin
    case FDragKind of
      dkSelect:
      begin
        FSelectionRectangle.BringToFront;
        FSelectionRectangle.Visible := True;
        LWidth := (X - FMouseStart.X);
        LHeight := (Y - FMouseStart.Y);
        LX := FMouseStart.X;
        LY := FMouseStart.Y;
        if LHeight < 0 then
        begin
          LY := LY + LHeight;
          LHeight := Abs(LHeight);
        end;

        if LWidth < 0 then
        begin
          LX := LX + LWidth;
          LWidth := Abs(LWidth);
        end;
        FSelectionRectangle.SetBounds(LX, LY, LWidth, LHeight);
      end;
      dkMove:
      begin
        Layout.Position.Point := PointF(FLayoutStart.X + (X - FMouseStart.X), FLayoutStart.Y + (Y - FMouseStart.Y));
        pbGrid.Repaint;
      end;
      dkWire:
      begin
        FLiveWire.Visible := True;
        UpdateWire(FLiveWire, FLiveWireStart, Layout.ScreenToLocal(Self.LocalToScreen(Pointf(X, Y))));
      end;
      dkNode:
      begin
        LDiff := PointF(X, Y) - FMouseStart;
        for LNode in FSelection do
          LNode.Position.Point := LNode.Position.Point + LDiff;
        FMouseStart := PointF(X, Y);
        UpdateAllConnections;
      end;
    end;
  end;
end;

procedure TNodeView.FrameMouseUp(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
var
  LWasMoved: Boolean;
  LRect: TRectF;
  LPin: TPin;
  LNode: TNode;
const
  CMinMouseMove = 4;
begin
  LWasMoved := FMouseStart.Distance(Pointf(X, Y)) > CMinMouseMove;
  FDragging := False;
  FSelectionRectangle.Visible := False;
  if Assigned(Root.Captured) and (Root.Captured.GetObject() = Self) then
    Root.Captured := nil;

  if not LWasMoved and (Button = TMouseButton.mbRight) then
  begin
    ShowNodeMenu(X, Y);
  end;

  if (Button = TMouseButton.mbLeft) and (FDragKind = dkSelect) and LWasMoved then
  begin
    LRect := FSelectionRectangle.BoundsRect;
    LRect.Offset(Layout.Position.Point);
    LRect.TopLeft := Self.LocalToScreen(LRect.TopLeft);
    LRect.BottomRight := Self.LocalToScreen(LRect.BottomRight);
    ApplySelection(LRect);
  end;

  if (Button = TMouseButton.mbLeft) and (FDragKind = dkWire) then
  begin
    if TryGetPinAt(Self.LocalToScreen(PointF(X, Y)), LPin, LNode) then
    begin
      if (FFromNode <> LNode) and (FFromPin.Direction <> LPin.Direction) and not NodeHasConnection(FFromNode, LPin) then
      begin
        Connect(FFromPin, LPin);
      end;
      FLiveWire.Visible := False;
    end
    else
      ShowNodeMenu(X, Y);
  end;
end;

procedure TNodeView.FrameMouseWheel(Sender: TObject; Shift: TShiftState;
  WheelDelta: Integer; var Handled: Boolean);
var
  LOldZoom, LNewZoom: Single;
  LMouseStart, LLayoutStart: TPointF;
  LService: IFMXMouseService;
const
  CMinZoom = 0.1;
  CMaxZoom = 1;
  CZoomStep = 1.15;
begin
  Handled := True;
  LOldZoom := Layout.Scale.X;
  if WheelDelta > 0 then
    LNewZoom := Min(CMaxZoom, LOldZoom * CZoomStep)
  else
    LNewZoom := Max(CMinZoom, LOldZoom / CZoomStep);

  if SameValue(LOldZoom, LNewZoom) then
    Exit;

  if TPlatformServices.Current.SupportsPlatformService(IFMXMouseService, LService) then
    LMouseStart := Self.ScreenToLocal(LService.GetMousePos());

  LLayoutStart := (LMouseStart - Layout.Position.Point) / LOldZoom;
  Layout.Scale.Point := PointF(LNewZoom, LNewZoom);
  Layout.Position.Point := LMouseStart - (LLayoutStart * LNewZoom);
  pbGrid.Repaint;
end;

function TNodeView.GetConnections: IReadOnlyCollection<TNodeConnection>;
begin
  Result := FConnections;
end;

function TNodeView.GetConnectionsByNode(ANode: TNode): IReadOnlyCollection<TNodeConnection>;
begin
  Result := FConnectionsByNode[ANode];
end;

function TNodeView.GetNodes: IReadOnlyCollection<TNode>;
begin
  Result := FNodes;
end;

procedure TNodeView.HandeNodesChanged(Sender: TObject; const Item: TNode;
  Action: TCollectionChangedAction);
begin
  case Action of
    caAdded:
    begin
      Item.OnPinPressed := HandlePinPressed;
      Item.OnMouseDown := HandleNodeMouseDown;
    end;
    caRemoved:
    begin
      Item.OnPinPressed := nil;
      Item.OnMouseDown := nil;
      FSelection.Remove(Item);
    end;
  end;
end;

procedure TNodeView.HandeSelectionChanged(Sender: TObject; const Item: TNode; Action: TCollectionChangedAction);
begin
  case Action of
    caAdded: Item.IsSelected := True;
    caRemoved: Item.IsSelected := False;
  end;
end;

procedure TNodeView.HandleAddNode(Sender: TObject);
var
  LNode: TNode;
  LTarget: TPin;
  LPos: TPointF;
begin
  LNode := FNodeClasses[(Sender as TMenuItem).Tag].Create(nil);
  AddNodeAtCursor(LNode);
  if FAutoConnectNode then
  begin
    LTarget := nil;
    case FFromPin.Direction of
      pdInput: LTarget := LNode.OutputPins.FirstOrDefault;
      pdOutput: LTarget := LNode.InputPins.FirstOrDefault;
    end;
    if Assigned(LTarget) then
    begin
      //before connecting, adjust node so the pin we will connect to is under the mouse cursor
      LPos := LTarget.LocalToScreen(LTarget.Center);
      LPos := Layout.ScreenToLocal(LPos);
      LNode.Position.Point := LNode.Position.Point + (LNode.Position.Point - LPos);
      Connect(FFromPin, LTarget);
    end;
  end;
end;

procedure TNodeView.HandleNodeMouseDown(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
var
  LNode: TNode;
begin
  LNode := Sender as TNode;
  if not FSelection.Contains(LNode) then
  begin
    if not (ssCtrl in Shift) then
      FSelection.Clear;
    FSelection.Add(LNode);
  end;
  FMouseStart := Self.ScreenToLocal(LNode.LocalToScreen(PointF(X, Y)));
  FDragging := True;
  FDragKind := dkNode;
  Root.Captured := Self;
end;

procedure TNodeView.HandlePinPressed(ANode: TNode; APin: TPin);
begin
  FDragging := True;
  FDragKind := dkWire;
  FLiveWireStart := Layout.ScreenToLocal(APin.LocalToScreen(APin.Center));
  Root.Captured := Self;
  FFromNode := ANode;
  FFromPin := APin;
end;

function TNodeView.NodeHasConnection(AFrom: TNode; AToPin: TPin): Boolean;
var
  LConnection: TNodeConnection;
begin
  for LConnection in FConnectionsByNode[AFrom] do
    if (LConnection.FromPin = AToPin) and (LConnection.ToPin = AToPin) then
      Exit(True);
  Result := False;
end;

procedure TNodeView.pbGridPaint(Sender: TObject; Canvas: TCanvas);
const
  CGridStep = 25.0;      // Base cell size in unscaled Layout units
  CMajorEvery = 5;       // Major line every 5 cells (125 units)
  CLineColor = $FF2B2E33;
  CMajorLineColor = $FF34383E;
  CBackground = $FF222428;
var
  LZoom, LScaledStep, LMajorStep: Single;
  LOffsetX, LOffsetY: Single;
  LStartX, LStartY, X, Y: Single;
  LIndex: Integer;
begin
  // 1. Fill dark workspace background
  Canvas.Fill.Kind := TBrushKind.Solid;
  Canvas.Fill.Color := CBackground;
  Canvas.FillRect(pbGrid.LocalRect, 0, 0, AllCorners, 1.0);

  LZoom := Layout.Scale.X;
  if LZoom <= 0.01 then
    Exit;

  LScaledStep := CGridStep * LZoom;
  LMajorStep := LScaledStep * CMajorEvery;

  Canvas.Stroke.Kind := TBrushKind.Solid;
  Canvas.Stroke.Thickness := 1.0;

  // 2. Draw minor grid lines (skip if zoomed out so far that lines crowd together)
  if LScaledStep >= 6.0 then
  begin
    Canvas.Stroke.Color := CLineColor;

    // Modulo keeps drawing strictly limited to the visible viewport
    LOffsetX := Layout.Position.X - Floor(Layout.Position.X / LScaledStep) * LScaledStep;
    LOffsetY := Layout.Position.Y - Floor(Layout.Position.Y / LScaledStep) * LScaledStep;

    X := LOffsetX;
    while X < pbGrid.Width do
    begin
      Canvas.DrawLine(PointF(X, 0), PointF(X, pbGrid.Height), 1.0);
      X := X + LScaledStep;
    end;

    Y := LOffsetY;
    while Y < pbGrid.Height do
    begin
      Canvas.DrawLine(PointF(0, Y), PointF(pbGrid.Width, Y), 1.0);
      Y := Y + LScaledStep;
    end;
  end;

  // 3. Draw major grid lines
  Canvas.Stroke.Color := CMajorLineColor;
  LOffsetX := Layout.Position.X - Floor(Layout.Position.X / LMajorStep) * LMajorStep;
  LOffsetY := Layout.Position.Y - Floor(Layout.Position.Y / LMajorStep) * LMajorStep;

  X := LOffsetX;
  while X < pbGrid.Width do
  begin
    Canvas.DrawLine(PointF(X, 0), PointF(X, pbGrid.Height), 1.0);
    X := X + LMajorStep;
  end;

  Y := LOffsetY;
  while Y < pbGrid.Height do
  begin
    Canvas.DrawLine(PointF(0, Y), PointF(pbGrid.Width, Y), 1.0);
    Y := Y + LMajorStep;
  end;
end;

procedure TNodeView.RegisterNodeClass(const ATitle: string; AClass: TNodeClass);
var
  LItem: TMenuItem;
begin
  LItem := TMenuItem.Create(Self);
  LItem.Text := ATitle;
  LItem.Tag := FNodeClasses.Add(AClass);
  LItem.OnClick := HandleAddNode;
  NodeMenu.AddObject(LItem);
end;

procedure TNodeView.ShowNodeMenu;
var
  LPosition: TPointF;
begin
  FAutoConnectNode := FLiveWire.Visible;
  LPosition := Self.LocalToScreen(PointF(X, Y));
  NodeMenu.Popup(LPosition.X, LPosition.Y);
  FLiveWire.Visible := False;
end;

function TNodeView.TryGetPinAt(APoint: TPointF; out APin: TPin; out ANode: TNode): Boolean;
var
  LControl: IControl;
  LObject: TFmxObject;
begin
  LControl := ObjectAtPoint(APoint);
  if Assigned(LControl) then
  begin
    LObject := LControl.GetObject();
    while Assigned(LObject) do
    begin
      if LObject is TPin then
      begin
        APin := TPin(LObject);
        ANode := APin.Owner as TNode;
        Exit(True);
      end;
      LObject := LObject.Parent;
    end;
  end;
  Result := False;
end;

procedure TNodeView.UpdateAllConnections;
var
  LConnection: TNodeConnection;
begin
  for LConnection in FConnections do
    LConnection.Update;
end;

procedure TNodeView.UpdateWire(APath: TPath; AStart, AEnd: TPointF);
var
  LMin: TPointF;
  LMax: TPointF;
begin
  LMin.X := Min(AStart.X, AEnd.X);
  LMin.Y := Min(AStart.Y, AEnd.Y);
  LMax.X := Max(AStart.X, AEnd.X);
  LMax.Y := Max(AStart.Y, AEnd.Y);
  APath.SetBounds(LMin.X, LMin.Y, LMax.X - LMin.X, LMax.Y - LMin.Y);
  APath.Data.Clear;
  APath.Data.MoveTo(AStart);
  APath.Data.LineTo(AEnd);
end;

end.
