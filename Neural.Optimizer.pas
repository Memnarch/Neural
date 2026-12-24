unit Neural.Optimizer;

interface

type
  TOptimizerFunc = reference to procedure(const Weights, Gradients: TArray<Single>);

  TOptimizers = record
  public
    class function SGD(const AlearningRate: Single): TOptimizerFunc; static;
  end;

implementation

{ TOptimizers }

{ TOptimizers }

class function TOptimizers.SGD(const AlearningRate: Single): TOptimizerFunc;
begin
  Result := procedure(const Weights, Gradients: TArray<Single>)
            var
              i: Integer;
            begin
              for i := Low(Weights) to High(Weights) do
                Weights[i] := Weights[i] - AlearningRate * Gradients[i];
            end;
end;

end.
