unit Neural.Network;

interface

uses
  Neural,
  Neural.Layers,
  Neural.Scheduler;

type
  TEpochProgression = reference to procedure(ACurrentEpoche: Integer; const ALoss: Single);
  TOnLayerFinished = reference to procedure(Index: Integer; ALayer: TNeuralLayer; const AOutput: TArray<Single>);

  TNeuralNetwork = class
  private
    FOnEpochProgression: TEpochProgression;
    FScheduler: IScheduler;
    FOnLayerDone: TOnLayerFinished;
  protected
    FLayers: TArray<TNeuralLayer>;
    FLongestLayer: Integer;
    FInputCount: Integer;
    FLoss: TLoss;
    procedure CopyValues(var ATarget: TArray<Single>; const ASource: TArray<Single>);
    procedure Backpropagade(const ALearningRate: Single; const APartialDerived: TArray<Single>);
  public
    destructor Destroy; override;
    procedure Build(const AInput: TShape; const ALayers: TArray<TNeuralLayer>; const ALoss: TLoss);
    function FeedForward(const AValues: TArray<Single>): TArray<Single>;
    procedure Train(const AData: TArray<TArray<Single>>; const AExpected: TArray<TArray<Single>>; AEpochs: Integer = 1000; ALearningRate: Single = 0.01);
    property OnEpochProgression: TEpochProgression read FOnEpochProgression write FOnEpochProgression;
    property OnLayerDone: TOnLayerFinished read FOnLayerDone write FOnLayerDone;
    property Scheduler: IScheduler read FScheduler write FScheduler;
    property Loss: TLoss read FLoss;
  end;

implementation

{$ExcessPrecision OFF}

uses
  System.Math,
  Spring.Collections;

{ TNeuralNetwork }

procedure TNeuralNetwork.Backpropagade(const ALearningRate: Single; const APartialDerived: TArray<Single>);
var
  i: Integer;
  LGradient: TArray<Single>;
begin
  LGradient := APartialDerived;
  for i := High(FLayers) downto Low(FLayers) do
    LGradient := FLayers[i].Backpropagade(LGradient, ALearningRate);
end;

procedure TNeuralNetwork.Build(const AInput: TShape; const ALayers: TArray<TNeuralLayer>; const ALoss: TLoss);
var
  LPrevOutput: TShape;
  LLayer: TNeuralLayer;
begin
  FLoss := ALoss;
  FInputCount := AInput.Size;
  FLongestLayer := FInputCount;
  FLayers := ALayers;
  LPrevOutput := AInput;
  for LLayer in FLayers do
  begin
    LLayer.Scheduler := FScheduler;
    LLayer.InputShape := LPrevOutput;
    LLayer.Build;
    LPrevOutput := LLayer.OutputShape;
  end;
end;

procedure TNeuralNetwork.CopyValues(var ATarget: TArray<Single>;
  const ASource: TArray<Single>);
var
  i: Integer;
begin
  for i := Low(ASource) to High(ASource) do
    ATarget[i] := ASource[i];
end;

destructor TNeuralNetwork.Destroy;
var
  LLayer: TNeuralLayer;
begin
  for LLayer in FLayers do
    LLayer.Free;
  inherited;
end;

function TNeuralNetwork.FeedForward(const AValues: TArray<Single>): TArray<Single>;
var
  LLayer: TNeuralLayer;
  i: Integer;
begin
  i := 0;
  Result := AValues;
  for LLayer in FLayers do
  begin
    Result := LLayer.FeedForward(Result);
    if Assigned(FOnLayerDone) then
    begin
      FOnLayerDone(i, LLayer, Result);
      Inc(i);
    end;
  end;
end;

procedure TNeuralNetwork.Train(const AData: TArray<TArray<Single>>;
  const AExpected: TArray<TArray<Single>>; AEpochs: Integer = 1000; ALearningRate: Single = 0.01);
var
  i, k, LIndex: Integer;
  LResults: TArray<Single>;
  LPartialDerived: TArray<Single>;
  LLoss: Single;
  LUpdateSteps: Integer;
  LIndices: IList<Integer>;
  LRandom: IEnumerable<Integer>;
begin
  LUpdateSteps := Max(1, AEpochs div 100);
  LIndices := TCollections.CreateList<Integer>;
  for i := Low(AData) to High(AData) do
    LIndices.Add(i);

  for i := 1 to AEpochs do
  begin
    LLoss := 0;
    LRandom := LIndices.Shuffled;
    for k := Low(AData) to High(AData) do
    begin
      LIndex := LRandom.ElementAt(k);
      LResults := FeedForward(AData[LIndex]);
      LLoss := LLoss + FLoss.Run(AExpected[LIndex], LResults);
      LPartialDerived := FLoss.Derive(AExpected[LIndex], LResults);
      Backpropagade(ALearningRate, LPartialDerived);
    end;
    LLoss := LLoss / Length(AData);
    if ((i mod LUpdateSteps) = 0) and Assigned(FOnEpochProgression) then
      FOnEpochProgression(i, LLoss);
  end;
end;

end.
