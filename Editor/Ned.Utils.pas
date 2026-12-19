unit Ned.Utils;

interface

uses
  FMX.Objects,
  System.Types;

procedure UpdateWire(APath: TPath; AStart, AEnd: TPointF);

implementation

uses
  System.Math;

procedure UpdateWire(APath: TPath; AStart, AEnd: TPointF);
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
  APath.SendToBack;
end;

end.
