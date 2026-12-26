unit Neural.Network;

interface

uses
  Neural,
  Neural.Layers,
  Neural.Scheduler,
  Neural.Optimizer,
  Spring.Collections;

type
  TOnLayerFinished = reference to procedure(Index: Integer; ALayer: TNeuralLayer; const AOutput: TArray<Single>);

  TNeuralNetwork = class
  private
    FScheduler: IScheduler;
    FOnLayerDone: TOnLayerFinished;
    FOptimizer: TOptimizerFunc;
  protected
    FLayers: TArray<TNeuralLayer>;
    FLongestLayer: Integer;
    FInputCount: Integer;
    procedure CopyValues(var ATarget: TArray<Single>; const ASource: TArray<Single>);
  public
    destructor Destroy; override;
    procedure Build(const AInput: TShape; const ALayers: TArray<TNeuralLayer>);
    function CreateContext: IList<TNeuralLayerContext>;
    function FeedForward(const AValues: TArray<Single>; const AContext: IList<TNeuralLayerContext>): TArray<Single>;
    procedure Backpropagade(const APartialDerived: TArray<Single>; const AContext: IList<TNeuralLayerContext>);
    property OnLayerDone: TOnLayerFinished read FOnLayerDone write FOnLayerDone;
    property Scheduler: IScheduler read FScheduler write FScheduler;
    property Optimizer: TOptimizerFunc read FOptimizer write FOptimizer;
  end;

implementation

{$ExcessPrecision OFF}

uses
  System.Math;

{ TNeuralNetwork }

procedure TNeuralNetwork.Backpropagade(const APartialDerived: TArray<Single>; const AContext: IList<TNeuralLayerContext>);
var
  i: Integer;
  LGradient: TArray<Single>;
begin
  LGradient := APartialDerived;
  for i := High(FLayers) downto Low(FLayers) do
    LGradient := FLayers[i].Backpropagade(LGradient, AContext[i]);
end;

procedure TNeuralNetwork.Build(const AInput: TShape; const ALayers: TArray<TNeuralLayer>);
var
  LPrevOutput: TShape;
  LLayer: TNeuralLayer;
begin
  FInputCount := AInput.Size;
  FLongestLayer := FInputCount;
  FLayers := ALayers;
  LPrevOutput := AInput;
  for LLayer in FLayers do
  begin
    LLayer.Optimizer := FOptimizer;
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

function TNeuralNetwork.CreateContext: IList<TNeuralLayerContext>;
var
  LLayer: TNeuralLayer;
begin
  Result := TCollections.CreateObjectList<TNeuralLayerContext>();
  for LLayer in FLayers do
    Result.Add(LLayer.CreateContext());
end;

destructor TNeuralNetwork.Destroy;
var
  LLayer: TNeuralLayer;
begin
  for LLayer in FLayers do
    LLayer.Free;
  inherited;
end;

function TNeuralNetwork.FeedForward(const AValues: TArray<Single>; const AContext: IList<TNeuralLayerContext>): TArray<Single>;
var
  LLayer: TNeuralLayer;
  i: Integer;
begin
  Result := AValues;
  for i := Low(FLayers) to High(FLayers) do
  begin
    LLayer := FLayers[i];
    Result := LLayer.FeedForward(Result, AContext[i]);
    if Assigned(FOnLayerDone) then
      FOnLayerDone(i, LLayer, Result);
  end;
end;

end.
