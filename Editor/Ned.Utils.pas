unit Ned.Utils;

interface

uses
  FMX.Objects,
  System.Types;

procedure UpdateWire(APath: TPath; AStart, AEnd: TPointF);

function HashString(const AText: string): string;

implementation

uses
  System.Math,
  System.Hash,
  System.SysUtils;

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

function HashString(const AText: string): string;
var
  LBytes: TByteDynArray;
begin
  LBytes := THashSHA1.GetHashBytes(AText);
  Result := TGuid.Create(LBytes, 0).ToString();
end;

end.
