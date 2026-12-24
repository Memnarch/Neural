unit Neural.Network;

interface

uses
  Neural,
  Neural.Layers,
  Neural.Scheduler,
  Neural.Optimizer;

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
    function FeedForward(const AValues: TArray<Single>): TArray<Single>;
    procedure Backpropagade(const APartialDerived: TArray<Single>);
    property OnLayerDone: TOnLayerFinished read FOnLayerDone write FOnLayerDone;
    property Scheduler: IScheduler read FScheduler write FScheduler;
    property Optimizer: TOptimizerFunc read FOptimizer write FOptimizer;
  end;

implementation

{$ExcessPrecision OFF}

uses
  System.Math,
  Spring.Collections;

{ TNeuralNetwork }

procedure TNeuralNetwork.Backpropagade(const APartialDerived: TArray<Single>);
var
  i: Integer;
  LGradient: TArray<Single>;
begin
  LGradient := APartialDerived;
  for i := High(FLayers) downto Low(FLayers) do
    LGradient := FLayers[i].Backpropagade(LGradient);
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
    LLayer.Scheduler := FScheduler;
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

end.
