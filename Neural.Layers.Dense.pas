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
    FBiases: TArray<Single>;
    FLastOutput: TNums;
    FLastFeedForward: TNums;
    FLastBackpropagade: TNums;
    FLastInput: TArray<Single>;
    FBackPropagationBuffer: TArray<TNums>;
    function RunNode(const AInputs, AWeights: TArray<Single>; ABias: Single): Single;
    procedure RunNodeBackwards(const AResult, Gradient, ALearnRate: Single; var AWeights: TArray<Single>; var ABias: Single; var TargetGradients: TNums);
  public
    constructor Create(ACount: Integer; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; override;
    function FeedForward(const Input: TArray<Single>): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>; const ALearningRate: Single): TArray<Single>; override;
  end;

implementation

{$EXCESSPRECISION OFF}
{$POINTERMATH ON}

{ TDenseLayer }

function TDenseLayer.Backpropagade(const AGradients: TArray<Single>;
  const ALearningRate: Single): TArray<Single>;
var
  LTarget: TArray<Single>;
  i, k, LRuns: Integer;
const
  CBatch = 32;
begin
  FLastBackpropagade.FillZero;
  RunScheduled(Length(FWeights),
    procedure(Index: Integer)
    begin
      FBackPropagationBuffer[Index].FillZero;
      RunNodeBackwards(FLastFeedForward[Index], AGradients[Index], ALearningRate, FWeights[Index], FBiases[Index], FBackPropagationBuffer[Index]);
    end
  );

  FLastBackpropagade.FillZero;
  LTarget := FLastBackpropagade.Flat;
  Result := LTarget;
  LRuns := Length(LTarget) div CBatch;
  if LRuns > 0 then
    RunScheduled(LRuns,
      procedure(Index: Integer)
      var
        k, i, LStart: Integer;
        LRef, LTargetRef: System.PSingle;
      begin
        LStart := Index * CBatch;
        LTargetRef := @LTarget[LStart];
        for k := Low(FBackPropagationBuffer) to High(FBackPropagationBuffer) do
        begin
          LRef := FBackPropagationBuffer[k].Ref(LStart);
          for i := 0 to Pred(CBatch) do
            LTargetRef[i] := LTargetRef[i] + LRef[i];
        end
      end
    );

  for i := Length(LTarget) - (Length(LTarget) mod CBatch) to High(LTarget) do
    for k := Low(FBackPropagationBuffer) to High(FBackPropagationBuffer) do
      LTarget[i] := LTarget[i] + FBackPropagationBuffer[k][i];
end;

procedure TDenseLayer.Build;
var
  i: Integer;
  LInputs: Integer;
begin
  inherited;
  SetLength(FBackPropagationBuffer, FNeuronCount);
  SetLength(FWeights, FNeuronCount);
  SetLength(FBiases, FNeuronCount);
  FOutputShape := TShape.Create(FNeuronCount);
  FLastOutput.Reshape(FOutputShape);
  FLastFeedForward.Reshape(FOutputShape);
  FLastBackpropagade.Reshape(FInputShape);
  LInputs := FInputShape.Size;
  for i := Low(FWeights) to High(FWeights) do
  begin
    FWeights[i] := FWeightInitializer([LInputs]).Flat;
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
  const AResult, Gradient, ALearnRate: Single;
  var AWeights: TArray<Single>;
  var ABias: Single;
  var TargetGradients: TNums);
var
  i: Integer;
  LDerived, LGradient: Single;
begin
  LDerived := FActivation.Derive(AResult);
  for i := Low(AWeights) to High(AWeights) do
  begin
    LGradient := FLastInput[i] * LDerived;
    TargetGradients[i] := TargetGradients[i] + AWeights[i] * LDerived * Gradient;
    AWeights[i] := AWeights[i] - (ALearnRate * Gradient * LGradient);
  end;
  ABias := ABias - (ALearnRate * Gradient * LDerived);
end;

end.
