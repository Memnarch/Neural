unit Neural.Layers.Dense;

interface

uses
  Windows,
  Neural,
  Neural.Layers;

type
  PSingle = System.PSingle;

  TDenseLayerContext = class(TNeuralLayerContext)
  protected
    FWeightGradients: TArray<TArray<Single>>;
    FBiasGradients: TArray<Single>;
    FLastOutput: TNums;
    FLastFeedForward: TNums;
    FLastBackpropagade: TNums;
    FLastInput: TArray<Single>;
    FBackPropagationBuffer: TArray<TNums>;
  public
    constructor Create(const AInputShape, AOutputShape: TShape; ANeuronCount: Integer);
  end;

  TDenseLayer = class(TNeuralLayer)
  private
    FNeuronCount: Integer;
    FWeights: TArray<TArray<Single>>;
    FBiases: TArray<Single>;
    function RunNode(const AInputs, AWeights: TArray<Single>; ABias: Single): Single;
    procedure RunNodeBackwards(const AResult, Gradient: Single; var AWeights, AWeightGradients: TArray<Single>; var ABiasGradient: Single; const TargetGradients, LastInput: TArray<Single>);
  public
    constructor Create(ACount: Integer; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; override;
    function CreateContext: TNeuralLayerContext; override;
    function FeedForward(const Input: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; override;
  end;

implementation

{$EXCESSPRECISION OFF}
{$POINTERMATH ON}

{ TDenseLayer }

function TDenseLayer.Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>;
var
  LTarget, LValues: TArray<Single>;
  i, k, LIndex: Integer;
  LContext: TDenseLayerContext absolute AContext;
begin
  with LContext do
  begin
    FLastBackpropagade.FillZero;
    for LIndex := 0 to High(FWeights) do
    begin
      FBackPropagationBuffer[LIndex].FillZero;
      RunNodeBackwards(FLastFeedForward[LIndex], AGradients[LIndex], FWeights[LIndex], FWeightGradients[LIndex], FBiasGradients[LIndex], FBackPropagationBuffer[LIndex].Flat, FLastInput);
    end;

    Optimizer(FBiases, FBiasGradients);
    LTarget := FLastBackpropagade.Flat;
    Result := LTarget;
    for k := Low(FBackPropagationBuffer) to High(FBackPropagationBuffer) do
    begin
      LValues := FBackPropagationBuffer[k].Flat;
      for i := Low(LValues) to High(LValues) do
          LTarget[i] := LTarget[i] + LValues[i];
    end;
  end;
end;

procedure TDenseLayer.Build;
var
  i: Integer;
  LInputs: Integer;
begin
  inherited;
  SetLength(FWeights, FNeuronCount);
  SetLength(FBiases, FNeuronCount);
  FOutputShape := TShape.Create(FNeuronCount);
  LInputs := FInputShape.Size;
  for i := Low(FWeights) to High(FWeights) do
  begin
    FWeights[i] := FWeightInitializer([LInputs]).Flat;
    FBiases[i] := 0;
  end;
end;

constructor TDenseLayer.Create(ACount: Integer; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil);
begin
  inherited Create(AActivation, AWeightInitializer);
  FNeuronCount := ACount;
end;

function TDenseLayer.CreateContext: TNeuralLayerContext;
begin
  Result := TDenseLayerContext.Create(FInputShape, FOutputShape, FNeuronCount);
end;

function TDenseLayer.FeedForward(const Input: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>;
var
  LIndex: Integer;
  LContext: TDenseLayerContext absolute AContext;
begin
  with LContext do
  begin
    FLastInput := Input;
    for LIndex := 0 to High(FWeights) do
    begin
      FLastOutput[LIndex] := RunNode(Input, FWeights[LIndex], FBiases[LIndex]);
      FLastFeedForward[LIndex] := FActivation.Run(FLastOutput[LIndex]);
    end;
    Result := FLastFeedForward.Flat;
  end;
end;

function TDenseLayer.RunNode(const AInputs, AWeights: TArray<Single>;
  ABias: Single): Single;
var
  i: Integer;
begin
  Result := ABias;
  for i := Low(AWeights) to High(AWeights) do
    Result := Result + AInputs[i] * AWeights[i];
end;

procedure TDenseLayer.RunNodeBackwards(
  const AResult, Gradient: Single;
  var AWeights, AWeightGradients: TArray<Single>;
  var ABiasGradient: Single;
  const TargetGradients, LastInput: TArray<Single>);
var
  i: Integer;
  LDerived, LDelta: Single;
begin
  LDerived := FActivation.Derive(AResult);
  LDelta := Gradient * LDerived;
  for i := Low(AWeights) to High(AWeights) do
  begin
    TargetGradients[i] := TargetGradients[i] + AWeights[i] * LDelta;
    AWeightGradients[i] := LastInput[i] * LDelta;
  end;
  ABiasGradient := LDelta;
  Optimizer(AWeights, AWeightGradients);
end;

{ TDenseLayerContext }

constructor TDenseLayerContext.Create(const AInputShape, AOutputShape: TShape; ANeuronCount: Integer);
var
  i: Integer;
  LInputs: Integer;
begin
  inherited Create;
  SetLength(FBackPropagationBuffer, ANeuronCount);
  SetLength(FWeightGradients, ANeuronCount);
  SetLength(FBiasGradients, ANeuronCount);
  FLastOutput.Reshape(AOutputShape);
  FLastFeedForward.Reshape(AOutputShape);
  FLastBackpropagade.Reshape(AInputShape);
  LInputs := AInputShape.Size;
  for i := 0  to Pred(ANeuronCount) do
  begin
    SetLength(FWeightGradients[i], LInputs);
    FBackPropagationBuffer[i].Reshape([LInputs]);
  end;
end;

end.
