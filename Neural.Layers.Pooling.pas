unit Neural.Layers.Pooling;

interface

uses
  System.Types,
  Neural,
  Neural.Layers;

type
  TMaxPoolingLayerContext = class(TNeuralLayerContext)
  protected
    FLastOutput: TNums;
    FLastBackpropagate: TNums;
    FMaxIndices: TArray<Integer>;
  public
    constructor Create(const AInput, AOutput: TShape);
  end;

  TMaxPoolingLayer = class(TNeuralLayer)
  private
    FSize: TSize;
    function Sample(X, Y, Z: Integer; const AInput: TNums; AOutRow: System.PSingle): Integer;
  public
    constructor Create(const ASize: TSize); reintroduce;
    procedure Build; override;
    function CreateContext: TNeuralLayerContext; override;
    function FeedForward(const Input: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<System.Single>; override;
  end;

implementation

{$EXCESSPRECISION OFF}
{$POINTERMATH ON}

{ TMaxPoolingLayer }

function TMaxPoolingLayer.Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<System.Single>;
var
  i: Integer;
  LTarget: TArray<Single>;
  LContext: TMaxPoolingLayerContext absolute AContext;
begin
  with LContext do
  begin
    FLastBackpropagate.FillZero;
    LTarget := FLastBackpropagate.Flat;
    for i := Low(AGradients) to High(AGradients) do
      LTarget[FMaxIndices[i]] := AGradients[i];
    Result := LTarget;
  end;
end;

procedure TMaxPoolingLayer.Build;
begin
  inherited;
  FOutputShape := Copy(FInputShape);
  FOutputShape[0] := FInputShape[0] div FSize.cx;
  FOutputShape[1] := FInputShape[1] div FSize.cy;
end;

constructor TMaxPoolingLayer.Create(const ASize: TSize);
begin
  inherited Create(TActivation.Identity, nil);
  FSize := ASize;
end;

function TMaxPoolingLayer.CreateContext: TNeuralLayerContext;
begin
  Result := TMaxPoolingLayerContext.Create(FInputShape, FOutputShape);
end;

function TMaxPoolingLayer.FeedForward(
  const Input: TArray<Single>;
  const AContext: TNeuralLayerContext): TArray<Single>;
var
  x, y, z: Integer;
  LInput: TNums;
  LOutIndex: Integer;
  LOutRow: System.PSingle;
  LContext: TMaxPoolingLayerContext absolute AContext;
begin
  with LContext do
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
          FMaxIndices[LOutIndex] := Sample(X, Y, Z, LInput, LOutRow);
          Inc(LOutIndex);
        end;
      end;
    end;
    Result := FLastOutput.Flat;
  end;
end;

function TMaxPoolingLayer.Sample(X, Y, Z: Integer; const AInput: TNums; AOutRow: System.PSingle): Integer;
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
  Result := LMaxPtr - LBasePtr;
end;

{ TMaxPoolingLayerContext }

constructor TMaxPoolingLayerContext.Create(const AInput, AOutput: TShape);
begin
  inherited Create();
  FLastOutput.Reshape(AOutput);
  FLastBackpropagate.Reshape(AInput);
  SetLength(FMaxIndices, AOutput.Size);
end;

end.
