unit Neural.Layers;

interface

uses
  Neural,
  Neural.Optimizer,
  Neural.Scheduler;

type
  TNeuralLayerContext = class
  end;

  TNeuralLayer = class
  private
    FOptimizer: TOptimizerFunc;
  protected
    FInputShape: TShape;
    FOutputShape: TShape;
    FActivation: TActivation;
    FWeightInitializer: TInitializerFunc;
  public
    constructor Create(const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; virtual; abstract;
    function CreateContext: TNeuralLayerContext; virtual; abstract;
    function FeedForward(const Input: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; virtual; abstract;
    function Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; virtual; abstract;
    property InputShape: TShape read FInputShape write FInputShape;
    property OutputShape: TShape read FOutputShape;
    property Optimizer: TOptimizerFunc read FOptimizer write FOptimizer;
  end;


implementation

{ TNeuralLayer }

constructor TNeuralLayer.Create(const AActivation: TActivation; const AWeightInitializer: TInitializerFunc);
begin
  inherited Create();
  FActivation := AActivation;
  if Assigned(AWeightInitializer) then
    FWeightInitializer := AWeightInitializer
  else
    FWeightInitializer := TInitializers.Default();
end;

end.
