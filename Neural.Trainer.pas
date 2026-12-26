unit Neural.Trainer;

interface

uses
  Neural,
  Neural.Network;

type
  TEpochProgression = reference to procedure(ACurrentEpoche: Integer; const ALoss: Single);

  TNetworkTrainer = class
  private
    FLoss: TLoss;
    FOnEpochProgression: TEpochProgression;
  public
    constructor Create(const ALoss: TLoss);
    procedure Train(ANetwork: TNeuralNetwork; const AData: TArray<TArray<Single>>; const AExpected: TArray<TArray<Single>>; AEpochs: Integer = 1000);
    procedure Validation(ANetwork: TNeuralNetwork; const AData: TArray<TArray<Single>>; const AExpected: TArray<TArray<Single>>; out ADataLoss, AAccuracy: Single);
    property OnEpochProgression: TEpochProgression read FOnEpochProgression write FOnEpochProgression;
    property Loss: TLoss read FLoss;
  end;

implementation

uses
  System.Math,
  Spring.Collections,
  Neural.Layers;

{ TNetworkTrainer }

constructor TNetworkTrainer.Create(const ALoss: TLoss);
begin
  inherited Create();
  FLoss := ALoss;
end;

procedure TNetworkTrainer.Train(ANetwork: TNeuralNetwork; const AData, AExpected: TArray<TArray<Single>>; AEpochs: Integer);
var
  i, k, LIndex: Integer;
  LResults: TArray<Single>;
  LPartialDerived: TArray<Single>;
  LLoss: Single;
  LUpdateSteps: Integer;
  LIndices: IList<Integer>;
  LRandom: IEnumerable<Integer>;
  LContext: IList<TNeuralLayerContext>;
begin
  LUpdateSteps := Max(1, AEpochs div 100);
  LIndices := TCollections.CreateList<Integer>;
  for i := Low(AData) to High(AData) do
    LIndices.Add(i);

  LContext := ANetwork.CreateContext();
  for i := 1 to AEpochs do
  begin
    LLoss := 0;
    LRandom := LIndices.Shuffled;
    for k := Low(AData) to High(AData) do
    begin
      LIndex := LRandom.ElementAt(k);
      LResults := ANetwork.FeedForward(AData[LIndex], LContext);
      LLoss := LLoss + FLoss.Run(AExpected[LIndex], LResults);
      LPartialDerived := FLoss.Derive(AExpected[LIndex], LResults);
      ANetwork.Backpropagade(LPartialDerived, LContext);
    end;
    LLoss := LLoss / Length(AData);
    if ((i mod LUpdateSteps) = 0) and Assigned(FOnEpochProgression) then
      FOnEpochProgression(i, LLoss);
  end;
end;

procedure TNetworkTrainer.Validation(ANetwork: TNeuralNetwork; const AData,
  AExpected: TArray<TArray<Single>>; out ADataLoss, AAccuracy: Single);
var
  i: Integer;
  LLos: Single;
  LAccuracy: Single;
  LResult: TArray<Single>;
  LContext: IList<TNeuralLayerContext>;
begin
  LLos := 0;
  LAccuracy := 0;
  LContext := ANetwork.CreateContext();
  for i := Low(AData) to High(AData) do
  begin
    LResult := ANetwork.FeedForward(AData[i], LContext);
    ANetwork.OnLayerDone := nil;
    LLos := LLos + FLoss.Run(AExpected[i], LResult);
    if (LResult[0] > LResult[1]) and (AExpected[i][0] > 0) then
      LAccuracy := LAccuracy + 1
    else if (LResult[1] > LResult[0]) and (AExpected[i][1] > 0) then
      LAccuracy := LAccuracy + 1;
  end;
  ADataLoss := LLos / Length(AData);
  AAccuracy := LAccuracy / Length(AData);
end;

end.
