unit Ned.Theme;

interface

uses
  System.UITypes,
  FMX.Types,
  FMX.Controls;

type
  TTheme = record
  public
    const
      WireColor = TAlphaColors.White;
    class function GetSelectionColor(AControl: TControl): TAlphaColor; static;
  end;

implementation

uses
  FMX.Styles,
  FMX.Forms,
  FMX.Graphics;

{ TTheme }

class function TTheme.GetSelectionColor(AControl: TControl): TAlphaColor;
var
  LStyle: TFmxObject;
begin
  Result := $401E90FF;
  LStyle := TStyleManager.ActiveStyleForScene(AControl.Scene).FindStyleResource('editstyle').FindStyleResource('selection');
  if LStyle is TBrushObject then
    Result := TBrushObject(LStyle).Brush.Color
end;

end.
