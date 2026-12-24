unit Neural.Layers.Pooling;

interface

uses
  System.Types,
  Neural,
  Neural.Layers;

type
  TMaxPoolingLayer = class(TNeuralLayer)
  private
    FSize: TSize;
    FLastOutput: TNums;
    FLastBackpropagate: TNums;
    FMaxIndices: TArray<Integer>;
    procedure Sample(X, Y, Z, AOutIdx: Integer; const AInput: TNums; AOutRow: System.PSingle);
  public
    constructor Create(const ASize: TSize); reintroduce;
    procedure Build; override;
    function FeedForward(const Input: TArray<Single>): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>): TArray<System.Single>; override;
  end;

implementation

{$EXCESSPRECISION OFF}
{$POINTERMATH ON}

{ TMaxPoolingLayer }

function TMaxPoolingLayer.Backpropagade(const AGradients: TArray<Single>): TArray<System.Single>;
var
  i: Integer;
  LTarget: TArray<Single>;
begin
  FLastBackpropagate.FillZero;
  LTarget := FLastBackpropagate.Flat;
  for i := Low(AGradients) to High(AGradients) do
    LTarget[FMaxIndices[i]] := AGradients[i];
  Result := LTarget;
end;

procedure TMaxPoolingLayer.Build;
begin
  inherited;
  FOutputShape := Copy(FInputShape);
  FOutputShape[0] := FInputShape[0] div FSize.cx;
  FOutputShape[1] := FInputShape[1] div FSize.cy;

  FLastOutput.Reshape(FOutputShape);
  FLastBackpropagate.Reshape(FInputShape);
  SetLength(FMaxIndices, FOutputShape.Size);
end;

constructor TMaxPoolingLayer.Create(const ASize: TSize);
begin
  inherited Create(TActivation.Identity, nil);
  FSize := ASize;
end;

function TMaxPoolingLayer.FeedForward(
  const Input: TArray<Single>): TArray<Single>;
var
  x, y, z: Integer;
  LInput: TNums;
  LOutIndex: Integer;
  LOutRow: System.PSingle;
begin
  LInput := TNums.Create(FInputShape, Input);
  LOutIndex := 0;
  for z := 0 to Pred(FOutputShape.Depth) do
  begin
    for y := 0 to Pred(FOutputShape.Height) do
    begin
      LOutRow := FLastOutput.Ref(0, y, z);
      for x := 0 to Pred(FOutputShape.Width) do
      begin
        Sample(X, Y, Z, LOutIndex, LInput, LOutRow);
        Inc(LOutIndex);
      end;
    end;
  end;
  Result := FLastOutput.Flat;
end;

procedure TMaxPoolingLayer.Sample(X, Y, Z, AOutIdx: Integer; const AInput: TNums; AOutRow: System.PSingle);
var
  i, k, LX, LY, LWidth: Integer;
  LVal, LCurrent: System.Single;
  LInRow, LMaxPtr, LBasePtr: System.PSingle;
begin
  LX := X*FSize.cx;
  LY := Y*FSize.cy;

  LWidth := FInputShape.Width;
  LBasePtr := AInput.Ref(0, 0, 0);
  LInRow := AInput.Ref(LX, LY, Z);
  LMaxPtr := LInRow;
  LVal := LInRow[0];

  for k := 0 to Pred(FSize.cy) do
  begin
    for i := 0 to Pred(FSize.cx) do
    begin
      LCurrent := LInRow[i];
      if LCurrent > LVal then
      begin
        LVal := LCurrent;
        LMaxPtr := @LInRow[i];
      end;
    end;
    Inc(LInRow, LWidth);
  end;
  AOutRow[X] := LVal;
  FMaxIndices[AOutIdx] := LMaxPtr - LBasePtr;
end;

end.
