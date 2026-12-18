unit Ned.NodeView;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation,
  Ned.Node,
  Spring.Collections, FMX.Menus, System.Actions, FMX.ActnList, FMX.Layouts,
  FMX.Objects;

type
  TDragKind = (dkSelect, dkMove);
  TNodeView = class(TFrame)
    PopupMenu1: TPopupMenu;
    MenuItem1: TMenuItem;
    ActionList1: TActionList;
    actDelete: TAction;
    Layout: TLayout;
    procedure MenuItem1Click(Sender: TObject);
    procedure actDeleteExecute(Sender: TObject);
    procedure FrameMouseDown(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure FrameMouseLeave(Sender: TObject);
    procedure FrameMouseUp(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure FrameMouseMove(Sender: TObject; Shift: TShiftState; X, Y: Single);
    procedure FrameMouseWheel(Sender: TObject; Shift: TShiftState;
      WheelDelta: Integer; var Handled: Boolean);
  private
    { Private declarations }
    FNodes: IList<TNode>;
    FFocusedNode: TNode;
    FDragging: Boolean;
    FDragKind: TDragKind;
    FMouseStart: TPointF;
    FLayoutStart: TPointF;
    FSelectionRectangle: TRectangle;
    procedure HandeNodesChanged(Sender: TObject; const Item: TNode; Action: TCollectionChangedAction);
    procedure HandleNodeFocused(Sender: TObject);
    procedure SetFocusedNode(ANode: TNode);
  public
    constructor Create(Owner: TComponent); override;
    destructor Destroy; override;
    { Public declarations }
    procedure AddNode(ANode: TNode);
    procedure AddNodeAtCursor(ANode: TNode);
    procedure DeleteNode(ANode: TNode);
    property FocusedNode: TNode read FFocusedNode write SetFocusedNode;
  end;

implementation

uses
  FMX.Platform,
  System.Math;

{$R *.fmx}

{ TNodeView }

procedure TNodeView.actDeleteExecute(Sender: TObject);
begin
  if Assigned(FocusedNode) then
    DeleteNode(FocusedNode);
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

constructor TNodeView.Create(Owner: TComponent);
begin
  inherited;
  FNodes := TCollections.CreateObjectList<TNode>();
  FNodes.OnChanged.Add(HandeNodesChanged);
  FSelectionRectangle := TRectangle.Create(Self);
  FSelectionRectangle.Opacity := 0.5;
  FSelectionRectangle.Visible := False;
  FSelectionRectangle.HitTest := False;
  FSelectionRectangle.Parent := Layout;
end;

procedure TNodeView.DeleteNode(ANode: TNode);
begin
  FNodes.Remove(ANode);
end;

destructor TNodeView.Destroy;
begin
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
    TMouseButton.mbLeft: FDragKind := dkSelect;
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
        LX := FMouseStart.X - FLayoutStart.X;
        LY := FMouseStart.Y - FLayoutStart.Y;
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
      dkMove: Layout.Position.Point := PointF(FLayoutStart.X + (X - FMouseStart.X), FLayoutStart.Y + (Y - FMouseStart.Y));
    end;
  end;
end;

procedure TNodeView.FrameMouseUp(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
begin
  FDragging := False;
  FSelectionRectangle.Visible := False;
  if Assigned(Root.Captured) and (Root.Captured.GetObject() = Self) then
    Root.Captured := nil;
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
    LMouseStart := Layout.ScreenToLocal(LService.GetMousePos());

  LLayoutStart := (LMouseStart - Layout.Position.Point) / LOldZoom;
  Layout.Scale.Point := PointF(LNewZoom, LNewZoom);
  Layout.Position.Point := LMouseStart - (LLayoutStart * LNewZoom);
end;

procedure TNodeView.HandeNodesChanged(Sender: TObject; const Item: TNode;
  Action: TCollectionChangedAction);
begin
  case Action of
    caAdded:
    begin
      Item.OnFocused := HandleNodeFocused;
    end;
    caRemoved:
    begin
      Item.OnFocused := nil;
      if Item = FFocusedNode then
        SetFocusedNode(nil);
    end;
  end;
end;

procedure TNodeView.HandleNodeFocused(Sender: TObject);
begin
  SetFocusedNode(Sender as TNode);
end;

procedure TNodeView.MenuItem1Click(Sender: TObject);
begin
  AddNodeAtCursor(TNode.Create(Self));
end;

procedure TNodeView.SetFocusedNode(ANode: TNode);
begin
  FFocusedNode := ANode;
end;

end.
