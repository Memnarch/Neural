unit Neural.Layers.Conv;

interface

uses
  Neural,
  Neural.Layers;

type
  TFilter = TNums;

  TConv2D = class(TNeuralLayer)
  private
    FKernelSize: TShape;
    FFilterCount: Integer;
    FFilters: TArray<TArray<TFilter>>;
    FLastInput: TNums;
    FLastOutput: TNums;
    FLastBackpropagade: TNums;
    procedure ApplyKernel(X, Y, Z: Integer; const Input, Target: PNums);
    procedure ApplySingleKernel(X, Y, Index: Integer; const Input, Target: TNums);
    procedure DeriveKernel(X, Y, Z, KernelIndex: Integer; AGradient: Single; const AOrigKernel: TNums; const AKernel, AInput, ATargetGradients: TNums);
    procedure RaiseInvalidShape;
  public
    constructor Create(AFilters: Integer; AKernelSize: TShape; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; override;
    function FeedForward(const Input: TArray<Single>): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>; const ALearningRate: Single): TArray<Single>; override;
  end;


implementation

uses
  SysUtils;

{ TConv2D }

{$ExcessPrecision OFF}
{$PointerMath ON }

procedure TConv2D.ApplyKernel(X, Y, Z: Integer; const Input, Target: PNums);
var
  LVal: Single;
  i, k, f: Integer;
  LKernels: TArray<TFilter>;
  LKernel: TFilter;
  LInputRef, LKernelRef: PSingle;
begin
  LVal := 0;
  LKernels := FFilters[Z];
  for f := 0 to High(LKernels) do
  begin
    LKernel := LKernels[f];
    for k := 0 to Pred(FKernelSize.Height)  do
    begin
      LInputRef := Input.Ref(X, k+Y, f);
      LKernelRef := LKernel.Ref(0, k);
      for i := 0 to Pred(FKernelSize.Width) do
        LVal := LVal + (LInputRef[i] * LKernelRef[i]);
    end;
  end;
  Target^[X, Y, Z] := FActivation.Run(LVal);
end;

procedure TConv2D.ApplySingleKernel(X, Y, Index: Integer; const Input, Target: TNums);
var
  LVals: TNums;
  i, k, m: Integer;
begin
  LVals := TNums.Create([InputShape.Depth]);
  for i := 0 to Pred(FKernelSize.Width) do
  begin
    for k := 0 to Pred(FKernelSize.Height) do
      for m := 0 to Pred(FInputShape.Depth) do
        LVals[m] := LVals[m] + (Input[i+X, k+Y, m] * FFilters[Index][m][i, k]);
  end;
  for m := 0 to Pred(LVals.Shape.Width) do
    Target[X, Y, m] := LVals[m];
end;

function TConv2D.Backpropagade(const AGradients: TArray<Single>;
  const ALearningRate: Single): TArray<Single>;
var
  LGradients: TNums;
begin
  FLastBackpropagade.FillZero;
  LGradients := TNums.Create(FOutputShape, AGradients);
  RunScheduled(FInputShape.Depth,
    procedure(Index: Integer)
    var
      LFilter: TFilter;
      LDKernel: TNums;
      LDRef, LKernelRef, LGradientRef: PSingle;
      i, k, f: Integer;
      LDActivated: Single;
    begin
      LDKernel := TNums.Create(FKernelSize + [FInputShape.Depth]);
      for f := 0 to High(FFilters) do
      begin
        LDKernel.FillZero;
        LFilter := FFilters[f][Index];
        for k := 0 to Pred(LGradients.Shape.Height) do
        begin
          LGradientRef := LGradients.Ref(0, k, f);
          for i := 0 to Pred(LGradients.Shape.Width) do
          begin
            LDActivated := FActivation.Derive(FLastOutput[i, k, f]) * LGradientRef[i];
            DeriveKernel(i, k, f, Index, LDActivated, LFilter, LDKernel, FLastInput, FLastBackpropagade);
          end;
        end;

        for k := 0 to Pred(LDKernel.Shape.Height) do
        begin
          LDRef := LDKernel.Ref(0, k, Index);
          LKernelRef := LFilter.Ref(0, k);
          for i := 0 to Pred(LDKernel.Shape.Width) do
              LKernelRef[i] := LKernelRef[i] - ALearningRate * LDRef[i];
        end;
      end;
    end);
  Result := FLastBackpropagade.Flat;
end;

procedure TConv2D.Build;
var
  i, k: Integer;
  LDepthScale: Single;
begin
  inherited;
  if Length(FKernelSize) <> 2 then
    RaiseInvalidShape;
  SetLength(FFilters, FFilterCount);
  LDepthScale := 1.0 / Sqrt(FInputShape.Depth);
  for i := Low(FFilters) to High(FFilters) do
  begin
    SetLength(FFilters[i], FInputShape.Depth);
    for k := 0 to Pred(FInputShape.Depth) do
      FFilters[i][k] := FWeightInitializer(FKernelSize) * LDepthScale;
  end;
  FOutputShape := Copy(FInputShape);
  FOutputShape[0] := FInputShape[0] - Pred(FKernelSize[0]);
  FOutputShape[1] := FInputShape[1] - Pred(FKernelSize[1]);
  FOutputShape[2] := FFilterCount;
  FLastOutput.Reshape(FOutputShape);
  FLastBackpropagade.Reshape(FInputShape);
end;

constructor TConv2D.Create(AFilters: Integer; AKernelSize: TShape;
  const AActivation: TActivation; const AWeightInitializer: TInitializerFunc);
begin
  inherited Create(AActivation, AWeightInitializer);
  FFilterCount := AFilters;
  FKernelSize := AKernelSize;
end;

procedure TConv2D.DeriveKernel(X, Y, Z, KernelIndex: Integer; AGradient: Single; const AOrigKernel: TNums; const AKernel, AInput, ATargetGradients: TNums);
var
  i, k: Integer;
  LInputRef, LTargetRef, LOrigKernelRef, LKernelRef: PSingle;
  LGradient: Single;
begin
  for k := 0 to Pred(AKernel.Shape.Height) do
  begin
    LInputRef := AInput.Ref(X, k+Y, KernelIndex);
    LTargetRef := ATargetGradients.Ref(X, Y+k, KernelIndex);
    LOrigKernelRef := AOrigKernel.Ref(0, k);
    LKernelRef := AKernel.Ref(0, k, KernelIndex);
    for i := 0 to Pred(AKernel.Shape.Width) do
    begin
      LGradient := LInputRef[i] * AGradient;
      LTargetRef[i] := LTargetRef[i] + LOrigKernelRef[i] * AGradient;
      LKernelRef[i] := LKernelRef[i] + LGradient;
    end;
  end;
end;

function TConv2D.FeedForward(const Input: TArray<Single>): TArray<Single>;
begin
  FLastOutput.FillZero;
  FLastInput := TNums.Create(FInputShape, Input);
  RunScheduled(FLastOutput.Shape.Depth,
    procedure(Index: Integer)
    var
      i, k: Integer;
    begin
      for i := 0 to Pred(FLastOutput.Shape.Width) do
      begin
        for k := 0 to Pred(FLastOutput.Shape.Height) do
            ApplyKernel(i, k, Index, @FLastInput, @FLastOutput);
      end;
    end
  );
  Result := FLastOutput.Flat;
end;

procedure TConv2D.RaiseInvalidShape;
begin
  raise Exception.Create('KernelShape must have 2 Dimensions');
end;

end.
