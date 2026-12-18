unit Ned.Node;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation, FMX.Objects;

type
  TNode = class(TFrame)
    Rectangle1: TRectangle;
    Rectangle2: TRectangle;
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
  public
    constructor Create(Owner: TComponent); override;
    property OnFocused: TNotifyEvent read FOnFocused write FOnFocused;
    { Public declarations }
  end;

implementation

{$R *.fmx}

constructor TNode.Create(Owner: TComponent);
begin
  inherited;
  Name := '';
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

end.
