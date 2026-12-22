unit Ned.Utils;

interface

uses
  FMX.Objects,
  System.Types;

procedure UpdateWire(APath: TPath; AStart, AEnd: TPointF);

function HashString(const AText: string): string;

function StringToArray(const AValues: string): TArray<Integer>;
function ArrayToString(const AValues: TArray<Integer>): string;

implementation

uses
  System.Math,
  System.Hash,
  System.SysUtils,
  System.StrUtils;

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

function StringToArray(const AValues: string): TArray<Integer>;
var
  LNumbers: TArray<string>;
  i: Integer;
begin
  LNumbers := SplitString(AValues, ',');
  SetLength(Result, Length(LNumbers));
  for i := 0 to High(LNumbers) do
    Result[i] := StrToIntDef(Trim(LNumbers[i]), 1);
end;

function ArrayToString(const AValues: TArray<Integer>): string;
var
  LText: string;
  i: Integer;
begin
  for i := 0 to High(AValues) do
  begin
    if i = 0 then
      LText := IntToStr(AValues[i])
    else
      LText := LText + ', ' + IntToStr(AValues[i]);
  end;
  Result := LText;
end;

end.
