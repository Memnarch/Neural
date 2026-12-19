unit Ned.Node;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation, FMX.Objects, FMX.Layouts,
  Ned.Node.Pin;

type
  TNode = class;
  TPinPressedEvent = procedure(Sender: TNode; Pin: TPin) of object;

  TNode = class(TFrame)
    titleRect: TRectangle;
    bgRect: TRectangle;
    Title: TText;
    lPinsLeft: TLayout;
    lPinsRight: TLayout;
    procedure FrameMouseMove(Sender: TObject; Shift: TShiftState; X, Y: Single);
    procedure FrameMouseDown(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure FrameMouseUp(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
    procedure FrameMouseLeave(Sender: TObject);
  private
    { Private declarations }
    FDragging: Boolean;
    FMouse: TPointF;
    FOnFocused: TNotifyEvent;
    FSelectionColor: TAlphaColor;
    FIsSelected: Boolean;
    FOnPinPressed: TPinPressedEvent;
    FOnMoved: TNotifyEvent;
    procedure SetIsSelected(const Value: Boolean);
    procedure HandlePinPressed(Sender: TObject);
  protected
    procedure AddPin(const ATitle: string; ADirection: TPinDirection);
  public
    constructor Create(Owner: TComponent); override;
    property OnFocused: TNotifyEvent read FOnFocused write FOnFocused;
    property IsSelected: Boolean read FIsSelected write SetIsSelected;
    property OnPinPressed: TPinPressedEvent read FOnPinPressed write FOnPinPressed;
    property OnMoved: TNotifyEvent read FOnMoved write FOnMoved;
    { Public declarations }
  end;

implementation

uses
  Ned.Theme;

{$R *.fmx}

procedure TNode.AddPin(const ATitle: string; ADirection: TPinDirection);
var
  LPin: TPin;
begin
  LPin := TPin.Create(Self);
  LPin.Align := TAlignLayout.Top;
  LPin.Direction := ADirection;
  LPin.Text1.Text := ATitle;
  LPin.OnPressed := HandlePinPressed;
  case ADirection of
    pdLeft: LPin.Parent := lPinsLeft;
    pdRight: LPin.Parent := lPinsRight;
  end;
end;

constructor TNode.Create(Owner: TComponent);
begin
  inherited;
  Name := '';
  FSelectionColor := TTheme.GetSelectionColor(Self);
  AddPin('In', pdLeft);
  AddPin('Out', pdRight);
end;

procedure TNode.FrameMouseDown(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
begin
  if Button = TMouseButton.mbLeft then
  begin
    FDragging := True;
    FMouse := PointF(X, Y);
    BringToFront;
    Repaint;
    if Assigned(FOnFocused) then
      FOnFocused(Self);
  end;
end;

procedure TNode.FrameMouseLeave(Sender: TObject);
begin
  FDragging := False;
end;

procedure TNode.FrameMouseMove(Sender: TObject; Shift: TShiftState; X,
  Y: Single);
begin
  if FDragging then
  begin
    Position.Point := PointF(Position.X +  (X - FMouse.X), Position.Y +  (Y - FMouse.Y));
    if Assigned(FOnMoved) then
      FOnMoved(Self);
  end;
end;

procedure TNode.FrameMouseUp(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
begin
  FDragging := False;
end;

procedure TNode.HandlePinPressed(Sender: TObject);
begin
  if Assigned(FOnPinPressed) then
    FOnPinPressed(Self, Sender as TPin)
end;

procedure TNode.SetIsSelected(const Value: Boolean);
begin
  FIsSelected := Value;
  if FIsSelected then
  begin
    bgRect.Stroke.Color := FSelectionColor;
    bgRect.Stroke.Thickness := 4;
    titleRect.Stroke.Color := FSelectionColor;
    titleRect.Stroke.Thickness := 4;
  end
  else
  begin
    bgRect.Stroke.Color := TAlphaColors.Black;
    bgRect.Stroke.Thickness := 1;
    titleRect.Stroke.Color := TAlphaColors.Black;
    titleRect.Stroke.Thickness := 1;
  end;
end;

end.
