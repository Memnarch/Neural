unit Ned.Node.Pin;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Objects;

type
  TPinDirection = (pdInput, pdOutput);

  TPin = class(TFrame)
    PinSurface: TCircle;
    Text1: TText;
    procedure FrameResized(Sender: TObject);
    procedure PinSurfaceMouseDown(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Single);
  private
    FPinDirection: TPinDirection;
    FOnPressed: TNotifyEvent;
    FID: string;
    procedure SetPinDirection(const Value: TPinDirection);
    procedure UpdateLayout;
    function GetCenter: TPointF;
    { Private declarations }
  public
    constructor Create(AOwner: TComponent); override;
    { Public declarations }
    property ID: string read FID write FID;
    property Center: TPointF read GetCenter;
    property Direction: TPinDirection read FPinDirection write SetPinDirection;
    property OnPressed: TNotifyEvent read FOnPressed write FOnPressed;
  end;

implementation

{$R *.fmx}

{ TPin }

constructor TPin.Create(AOwner: TComponent);
begin
  inherited;
  Direction := pdInput;
  Name := '';
end;

procedure TPin.FrameResized(Sender: TObject);
begin
  UpdateLayout;
end;

function TPin.GetCenter: TPointF;
begin
  Result := PinSurface.Position.Point;
  Result := PointF(Result.X + PinSurface.Width / 2, Result.Y + PinSurface.Height / 2);
end;

procedure TPin.PinSurfaceMouseDown(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Single);
begin
  if (Button = TMouseButton.mbLeft) and Assigned(FOnPressed) then
    FOnPressed(Self);
end;

procedure TPin.SetPinDirection(const Value: TPinDirection);
begin
  FPinDirection := Value;
  UpdateLayout;
end;

procedure TPin.UpdateLayout;
const
  CIdent = 1;
begin
  case FPinDirection of
    pdInput: PinSurface.Position.Point := PointF(PinSurface.Width / -2 + CIdent, (Height - PinSurface.Height) / 2);
    pdOutput: PinSurface.Position.Point := PointF(Width + PinSurface.Width / -2 - CIdent, (Height - PinSurface.Height) / 2);
  end;
end;

end.
