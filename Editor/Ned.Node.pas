unit Ned.Node;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation, FMX.Objects;

type
  TNode = class(TFrame)
    titleRect: TRectangle;
    bgRect: TRectangle;
    Title: TText;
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
    procedure SetIsSelected(const Value: Boolean);
  public
    constructor Create(Owner: TComponent); override;
    property OnFocused: TNotifyEvent read FOnFocused write FOnFocused;
    property IsSelected: Boolean read FIsSelected write SetIsSelected;
    { Public declarations }
  end;

implementation

uses
  Ned.Theme;

{$R *.fmx}

constructor TNode.Create(Owner: TComponent);
begin
  inherited;
  Name := '';
  FSelectionColor := TTheme.GetSelectionColor(Self);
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
  end;
end;

procedure TNode.FrameMouseUp(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
begin
  FDragging := False;
end;

procedure TNode.SetIsSelected(const Value: Boolean);
begin
  FIsSelected := Value;
  if FIsSelected then
  begin
    bgRect.Stroke.Color := FSelectionColor;
    bgRect.Stroke.Thickness := 2;
  end
  else
  begin
    bgRect.Stroke.Color := TAlphaColors.Black;
    bgRect.Stroke.Thickness := 1;
  end;
end;

end.
