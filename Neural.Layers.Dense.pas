unit Neural.Layers.Dense;

interface

uses
  Windows,
  Neural,
  Neural.Layers;

type
  PSingle = System.PSingle;
  TDenseLayer = class(TNeuralLayer)
  private
    FNeuronCount: Integer;
    FWeights: TArray<TArray<Single>>;
    FWeightGradients: TArray<TArray<Single>>;
    FBiases: TArray<Single>;
    FBiasGradients: TArray<Single>;
    FLastOutput: TNums;
    FLastFeedForward: TNums;
    FLastBackpropagade: TNums;
    FLastInput: TArray<Single>;
    FBackPropagationBuffer: TArray<TNums>;
    function RunNode(const AInputs, AWeights: TArray<Single>; ABias: Single): Single;
    procedure RunNodeBackwards(const AResult, Gradient: Single; var AWeights, AWeightGradients: TArray<Single>; var ABiasGradient: Single; const TargetGradients: TArray<Single>);
  public
    constructor Create(ACount: Integer; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; override;
    function FeedForward(const Input: TArray<Single>): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>): TArray<Single>; override;
  end;

implementation

{$EXCESSPRECISION OFF}
{$POINTERMATH ON}

{ TDenseLayer }

function TDenseLayer.Backpropagade(const AGradients: TArray<Single>): TArray<Single>;
var
  LTarget, LValues: TArray<Single>;
  i, k: Integer;
begin
  FLastBackpropagade.FillZero;
  RunScheduled(Length(FWeights),
    procedure(Index: Integer)
    begin
      FBackPropagationBuffer[Index].FillZero;
      RunNodeBackwards(FLastFeedForward[Index], AGradients[Index], FWeights[Index], FWeightGradients[Index], FBiasGradients[Index], FBackPropagationBuffer[Index].Flat);
    end
  );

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

procedure TDenseLayer.Build;
var
  i: Integer;
  LInputs: Integer;
begin
  inherited;
  SetLength(FBackPropagationBuffer, FNeuronCount);
  SetLength(FWeights, FNeuronCount);
  SetLength(FWeightGradients, FNeuronCount);
  SetLength(FBiases, FNeuronCount);
  SetLength(FBiasGradients, FNeuronCount);
  FOutputShape := TShape.Create(FNeuronCount);
  FLastOutput.Reshape(FOutputShape);
  FLastFeedForward.Reshape(FOutputShape);
  FLastBackpropagade.Reshape(FInputShape);
  LInputs := FInputShape.Size;
  for i := Low(FWeights) to High(FWeights) do
  begin
    FWeights[i] := FWeightInitializer([LInputs]).Flat;
    SetLength(FWeightGradients[i], Length(FWeights[i]));
    FBiases[i] := 0;
    FBackPropagationBuffer[i].Reshape([LInputs]);
  end;
end;

constructor TDenseLayer.Create(ACount: Integer; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil);
begin
  inherited Create(AActivation, AWeightInitializer);
  FNeuronCount := ACount;
end;

function TDenseLayer.FeedForward(const Input: TArray<Single>): TArray<Single>;
begin
  FLastInput := Input;
  RunScheduled(Length(FWeights),
    procedure(Index: Integer)
    begin
      FLastOutput[Index] := RunNode(Input, FWeights[Index], FBiases[Index]);
      FLastFeedForward[Index] := FActivation.Run(FLastOutput[Index]);
    end
  );
  Result := FLastFeedForward.Flat;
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
  const TargetGradients: TArray<Single>);
var
  i: Integer;
  LDerived, LDelta: Single;
begin
  LDerived := FActivation.Derive(AResult);
  LDelta := Gradient * LDerived;
  for i := Low(AWeights) to High(AWeights) do
  begin
    TargetGradients[i] := TargetGradients[i] + AWeights[i] * LDelta;
    AWeightGradients[i] := FLastInput[i] * LDelta;
  end;
  ABiasGradient := LDelta;
  Optimizer(AWeights, AWeightGradients);
end;

end.
