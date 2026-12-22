unit Ned.TrainingChart;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Math,
  System.Generics.Collections,
  FMX.Types, FMX.Graphics, FMX.Objects;

type
  TMetricPoint = record
    Epoch: Integer;
    Loss: Single;
    DataLoss: Single;
    Accuracy: Single; // 0.0 .. 1.0
  end;

  TTrainingChart = class(TPaintBox)
  private
    FData: TList<TMetricPoint>;
    procedure DrawSeries(ACanvas: TCanvas; const APlotRect: TRectF;
      AMaxY: Single; AColor: TAlphaColor; ADash: TStrokeDash;
      const AValueSelector: TFunc<TMetricPoint, Single>);
  protected
    procedure Paint; override;
  public
    constructor Create(AOwner: TComponent); override;
    destructor Destroy; override;
    procedure AddEpoch(AEpoch: Integer; ALoss, ADataLoss, AAccuracy: Single);
    procedure Clear;
  end;

implementation

constructor TTrainingChart.Create(AOwner: TComponent);
begin
  inherited;
  FData := TList<TMetricPoint>.Create;
end;

destructor TTrainingChart.Destroy;
begin
  FData.Free;
  inherited;
end;

procedure TTrainingChart.AddEpoch(AEpoch: Integer; ALoss, ADataLoss, AAccuracy: Single);
var
  LPt: TMetricPoint;
begin
  LPt.Epoch := AEpoch;
  LPt.Loss := ALoss;
  LPt.DataLoss := ADataLoss;
  LPt.Accuracy := EnsureRange(AAccuracy, 0.0, 1.0);
  FData.Add(LPt);
  Repaint;
end;

procedure TTrainingChart.Clear;
begin
  FData.Clear;
  Repaint;
end;

procedure TTrainingChart.DrawSeries(ACanvas: TCanvas; const APlotRect: TRectF;
  AMaxY: Single; AColor: TAlphaColor; ADash: TStrokeDash;
  const AValueSelector: TFunc<TMetricPoint, Single>);
var
  LPath: TPathData;
  I: Integer;
  LX, LY, LVal, LStepX: Single;
begin
  if FData.Count = 0 then
    Exit;

  LPath := TPathData.Create;
  try
    LStepX := APlotRect.Width / Max(1, FData.Count - 1);

    for I := 0 to FData.Count - 1 do
    begin
      LVal := AValueSelector(FData[I]);
      LX := APlotRect.Left + I * LStepX;
      // Y invertieren (oben = AMaxY, unten = 0)
      LY := APlotRect.Bottom - (EnsureRange(LVal / AMaxY, 0.0, 1.0) * APlotRect.Height);

      if I = 0 then
        LPath.MoveTo(PointF(LX, LY))
      else
        LPath.LineTo(PointF(LX, LY));
    end;

    ACanvas.Stroke.Kind := TBrushKind.Solid;
    ACanvas.Stroke.Color := AColor;
    ACanvas.Stroke.Thickness := 2.0;
    ACanvas.Stroke.Dash := ADash;

    if FData.Count = 1 then
      ACanvas.FillEllipse(TRectF.Create(APlotRect.Left - 3, LY - 3, APlotRect.Left + 3, LY + 3), 1.0)
    else
      ACanvas.DrawPath(LPath, 1.0);
  finally
    LPath.Free;
  end;
end;

procedure TTrainingChart.Paint;
const
  CMarginLeft = 52.0;   // Platz für linke Y-Achse (Loss)
  CMarginRight = 52.0;  // Platz für rechte Y-Achse (Accuracy)
  CMarginTop = 28.0;    // Platz für Legende oben
  CMarginBottom = 26.0; // Platz für Epochen-Labels unten
  CGridRows = 5;
var
  LPlotRect, LTextRect: TRectF;
  LMaxLoss, LY, LX, LLossTick, LStepX: Single;
  I, LXTickStep, LLastIdx: Integer;
  LPt: TMetricPoint;
begin
  inherited;

  // 1. Hintergrund
  Canvas.Fill.Kind := TBrushKind.Solid;
  Canvas.Fill.Color := $FF18191C;
  Canvas.FillRect(LocalRect, 4, 4, AllCorners, 1.0);

  LPlotRect := TRectF.Create(
    CMarginLeft,
    CMarginTop,
    Width - CMarginRight,
    Height - CMarginBottom
  );
  if (LPlotRect.Width <= 10) or (LPlotRect.Height <= 10) then
    Exit;

  // 2. Dynamisches Maximum für linke Loss-Achse ermitteln (mit 10% Headroom)
  LMaxLoss := 1.0;
  for LPt in FData do
    LMaxLoss := Max(LMaxLoss, Max(LPt.Loss, LPt.DataLoss) * 1.1);

  // 3. Horizontales Grid + linke & rechte Y-Achsen-Labels
  Canvas.Font.Size := 11;
  Canvas.Stroke.Kind := TBrushKind.Solid;
  Canvas.Stroke.Dash := TStrokeDash.Solid;
  Canvas.Stroke.Thickness := 1.0;

  for I := 0 to CGridRows do
  begin
    LY := LPlotRect.Bottom - (I / CGridRows) * LPlotRect.Height;

    // Horizontale Grid-Linie
    Canvas.Stroke.Color := $FF25282E;
    Canvas.DrawLine(PointF(LPlotRect.Left, LY), PointF(LPlotRect.Right, LY), 1.0);

    // Linke Achse: Loss-Wert
    LLossTick := (I / CGridRows) * LMaxLoss;
    Canvas.Fill.Color := $FFFF8A8A;
    LTextRect := TRectF.Create(4, LY - 8, CMarginLeft - 6, LY + 8);
    Canvas.FillText(LTextRect, FormatFloat('0.00', LLossTick), False, 1.0, [],
      TTextAlign.Trailing, TTextAlign.Center);

    // Rechte Achse: Accuracy in %
    Canvas.Fill.Color := $FF4EC9B0;
    LTextRect := TRectF.Create(LPlotRect.Right + 6, LY - 8, Width - 4, LY + 8);
    Canvas.FillText(LTextRect, Format('%d%%', [Round((I / CGridRows) * 100)]), False, 1.0, [],
      TTextAlign.Leading, TTextAlign.Center);
  end;

  // 4. Vertikales Grid + X-Achsen-Beschriftung (Epochen)
  if FData.Count > 0 then
  begin
    LLastIdx := FData.Count - 1;
    LStepX := LPlotRect.Width / Max(1, LLastIdx);

    // Schrittweite dynamisch wählen (~alle 60px ein Label, damit nichts überlappt)
    LXTickStep := Max(1, Ceil(60.0 / Max(1.0, LStepX)));

    Canvas.Fill.Color := $FFA0A6B2;
    for I := 0 to LLastIdx do
    begin
      if (I mod LXTickStep = 0) or (I = LLastIdx) then
      begin
        // Wenn der letzte Punkt zu nah am vorherigen Tick liegt, letzten überspringen
        if (I = LLastIdx) and (I > 0) and (I mod LXTickStep <> 0) and
           ((I mod LXTickStep) * LStepX < 36.0) then
          Continue;

        LX := LPlotRect.Left + I * LStepX;

        // Vertikale Grid-Linie
        Canvas.Stroke.Color := $FF22252A;
        Canvas.DrawLine(PointF(LX, LPlotRect.Top), PointF(LX, LPlotRect.Bottom), 1.0);

        // Epochen-Zahl unterhalb der X-Achse zentrieren
        LTextRect := TRectF.Create(LX - 24, LPlotRect.Bottom + 4, LX + 24, Height - 2);
        Canvas.FillText(LTextRect, FData[I].Epoch.ToString, False, 1.0, [],
          TTextAlign.Center, TTextAlign.Center);
      end;
    end;
  end;

  // 5. Legende oben zeichnen
  Canvas.Fill.Color := $FFFF6B6B;
  Canvas.FillText(TRectF.Create(LPlotRect.Left, 4, LPlotRect.Left + 80, 22),
    '■ Loss', False, 1.0, [], TTextAlign.Leading, TTextAlign.Center);

  Canvas.Fill.Color := $FFFFB74D;
  Canvas.FillText(TRectF.Create(LPlotRect.Left + 85, 4, LPlotRect.Left + 185, 22),
    '■ DataLoss', False, 1.0, [], TTextAlign.Leading, TTextAlign.Center);

  Canvas.Fill.Color := $FF4EC9B0;
  Canvas.FillText(TRectF.Create(LPlotRect.Left + 190, 4, LPlotRect.Left + 300, 22),
    '■ Accuracy', False, 1.0, [], TTextAlign.Leading, TTextAlign.Center);

  // 6. Datenreihen zeichnen
  DrawSeries(Canvas, LPlotRect, LMaxLoss, $FFFF6B6B, TStrokeDash.Solid,
    function(P: TMetricPoint): Single begin Result := P.Loss; end);

  DrawSeries(Canvas, LPlotRect, LMaxLoss, $FFFFB74D, TStrokeDash.Dash,
    function(P: TMetricPoint): Single begin Result := P.DataLoss; end);

  DrawSeries(Canvas, LPlotRect, 1.0, $FF4EC9B0, TStrokeDash.Solid,
    function(P: TMetricPoint): Single begin Result := P.Accuracy; end);
end;

end.
