unit Neural.Layers.Conv;

interface

uses
  Neural,
  Neural.Layers;

type
  TFilter = TNums;

  TConv2DLayerContext = class(TNeuralLayerContext)
  protected
    FFilterGradients: TArray<TNums>;
    FBiasGradients: TArray<Single>;
    FActivatedGradients: TNums;
    FLastInput: TNums;
    FLastOutput: TNums;
    FLastBackpropagade: TNums;
  public
    constructor Create(const Input, Output, AKernelSize: TShape; AFilterCount: Integer);
  end;

  TConv2D = class(TNeuralLayer)
  private
    FKernelSize: TShape;
    FFilterCount: Integer;
    FFilters: TArray<TNums>;
    FBias: TArray<Single>;
    procedure ApplyKernel(X, Y, Z: Integer; const Input: PNums; Target: PSingle);
    procedure DeriveKernel(X, Y, Z, KernelIndex: Integer; AGradient: Single; const AOrigKernel: TNumView; var AKernelGradients: TNumView; const AInput, ATargetGradients: TNums);
    procedure RaiseInvalidShape;
  public
    constructor Create(AFilters: Integer; AKernelSize: TShape; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; override;
    function CreateContext: TNeuralLayerContext; override;
    function FeedForward(const Input: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>; override;
  end;


implementation

uses
  SysUtils,
  Winapi.Windows;

{ TConv2D }

{$ExcessPrecision OFF}
{$PointerMath ON }

procedure TConv2D.ApplyKernel(X, Y, Z: Integer; const Input: PNums; Target: System.PSingle);
var
  LVal: Single;
  i, k, f, LWidth, LHeight, LDepth: Integer;
  LKernels: TNums;
  LKernel: TNumView;
  LInputRef, LKernelRef: System.PSingle;
begin
  LVal := FBias[Z];
  LKernels := FFilters[Z];
  LDepth := LKernels.Shape.Depth - 1;
  LHeight := FKernelSize.Height - 1;
  LWidth := FKernelSize.Width - 1;
  for f := 0 to LDepth do
  begin
    LKernel := LKernels.Select(f);
    for k := 0 to LHeight  do
    begin
      LInputRef := Input.Ref(X, k+Y, f);
      LKernelRef := LKernel.Ref(0, k);
      for i := 0 to LWidth do
        LVal := LVal + (LInputRef[i] * LKernelRef[i]);
    end;
  end;
  Target[X] := FActivation.Run(LVal);
end;

function TConv2D.Backpropagade(const AGradients: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>;
var
  LGradients: TNums;
  LDerivedBias, LActivated: Single;
  i, k, f, LIndex, LWidth, LHeight: Integer;
  LGradientRef, LOutputRef, LActivatedRef: System.PSingle;

  LFilter, LFilterGradient: TNumView;
  LContext: TConv2DLayerContext absolute AContext;
begin
  with LContext do
  begin
    FLastBackpropagade.FillZero;
    LGradients := TNums.Create(FOutputShape, AGradients);

    LWidth := LGradients.Shape.Width - 1;
    LHeight := LGradients.Shape.Height - 1;
    for f := 0 to Pred(FFilterCount) do
    begin
      LDerivedBias := 0;
      for k := 0 to LHeight do
      begin
        LGradientRef := LGradients.Ref(0, k, f);
        LOutputRef := FLastOutput.Ref(0, k, f);
        LActivatedRef := FActivatedGradients.Ref(0, k, f);
        for i := 0 to LWidth do
        begin
          LActivated := FActivation.Derive(LOutputRef[i]) * LGradientRef[i];
          LActivatedRef[i] := LActivated;
          LDerivedBias := LDerivedBias + LActivated;
        end;
      end;
      FBiasGradients[f] := LDerivedBias;
      //needed for the next stage, do it here
      FFilterGradients[f].FillZero;
    end;

    Optimizer(FBias, FBiasGradients);

    for LIndex := 0 to Pred(FInputShape.Depth) do
    begin
      for f := 0 to High(FFilters) do
      begin
        LFilter := FFilters[f].Select(LIndex);
        LFilterGradient := FFilterGradients[f].Select(LIndex);
        for k := 0 to Pred(LGradients.Shape.Height) do
        begin
          LActivatedRef := FActivatedGradients.Ref(0, k, f);
          for i := 0 to Pred(LGradients.Shape.Width) do
          begin
            LActivated :=  LActivatedRef[i];
            if LActivated <> 0 then
              DeriveKernel(i, k, f, LIndex, LActivated, LFilter, LFilterGradient, FLastInput, FLastBackpropagade);
          end;
        end;
      end;
    end;

    for f := 0 to Pred(FFilterCount) do
      Optimizer(FFilters[f].Flat, FFilterGradients[f].Flat);

    Result := FLastBackpropagade.Flat;
  end;
end;

procedure TConv2D.Build;
var
  i: Integer;
begin
  inherited;
  if Length(FKernelSize) <> 2 then
    RaiseInvalidShape;
  SetLength(FFilters, FFilterCount);
  for i := Low(FFilters) to High(FFilters) do
  begin
    FFilters[i] := FWeightInitializer(FKernelSize + [InputShape.Depth]);
  end;
  SetLength(FBias, FFilterCount);
  ZeroMemory(@FBias[0], FFilterCount * SizeOf(FBias[0]));
  FOutputShape := Copy(FInputShape);
  FOutputShape[0] := FInputShape[0] - Pred(FKernelSize[0]);
  FOutputShape[1] := FInputShape[1] - Pred(FKernelSize[1]);
  FOutputShape[2] := FFilterCount;
end;

constructor TConv2D.Create(AFilters: Integer; AKernelSize: TShape;
  const AActivation: TActivation; const AWeightInitializer: TInitializerFunc);
begin
  inherited Create(AActivation, AWeightInitializer);
  FFilterCount := AFilters;
  FKernelSize := AKernelSize;
end;

function TConv2D.CreateContext: TNeuralLayerContext;
begin
  Result := TConv2DLayerContext.Create(FInputShape, FOutputShape, FKernelSize, FFilterCount);
end;

procedure TConv2D.DeriveKernel(X, Y, Z, KernelIndex: Integer; AGradient: Single; const AOrigKernel: TNumView; var AKernelGradients: TNumView; const AInput, ATargetGradients: TNums);
var
  i, k, LWidth, LHeight: Integer;
  LInputRef, LTargetRef, LOrigKernelRef, LKernelGradientRef: System.PSingle;
  LGradient: Single;
begin
  LWidth := AOrigKernel.Shape[0] - 1;
  LHeight := AOrigKernel.Shape[1] - 1;
  for k := 0 to LHeight do
  begin
    LInputRef := AInput.Ref(X, k+Y, KernelIndex);
    LTargetRef := ATargetGradients.Ref(X, Y+k, KernelIndex);
    LOrigKernelRef := AOrigKernel.Ref(0, k);
    LKernelGradientRef := AKernelGradients.Ref(0, k);
    for i := 0 to LWidth do
    begin
      LGradient := LInputRef[i] * AGradient;
      LTargetRef[i] := LTargetRef[i] + LOrigKernelRef[i] * AGradient;
      LKernelGradientRef[i] := LKernelGradientRef[i] + LGradient;
    end;
  end;
end;

function TConv2D.FeedForward(const Input: TArray<Single>; const AContext: TNeuralLayerContext): TArray<Single>;
var
  i, k, LIndex, LWidth, LHeight, LDepth: Integer;
  LTargetRef: System.PSingle;
  LContext: TConv2DLayerContext absolute AContext;
begin
  with LContext do
  begin
    FLastOutput.FillZero;
    FLastInput := TNums.Create(FInputShape, Input);
    LWidth := FLastOutput.Shape.Width - 1;
    LHeight := FLastOutput.Shape.Height - 1;
    LDepth := FLastOutput.Shape.Depth - 1;
    for LIndex := 0 to LDepth do
    begin
      for k := 0 to LHeight do
      begin
        LTargetRef := FLastOutput.Ref(0, k, LIndex);
        for i := 0 to LWidth do
            ApplyKernel(i, k, LIndex, @FLastInput, LTargetRef);
      end;
    end;

    Result := FLastOutput.Flat;
  end;
end;

procedure TConv2D.RaiseInvalidShape;
begin
  raise Exception.Create('KernelShape must have 2 Dimensions');
end;

{ TConv2DLayerContext }

constructor TConv2DLayerContext.Create(const Input, Output, AKernelSize: TShape; AFilterCount: Integer);
var
  i: Integer;
  LFilterShape: TShape;
begin
  inherited Create();
  SetLength(FFilterGradients, AFilterCount);
  LFilterShape := AKernelSize + [Input.Depth];
  for i := 0  to Pred(AFilterCount) do
  begin
    FFilterGradients[i] := TNums.Create(LFilterShape);
  end;
  SetLength(FBiasGradients, AFilterCount);
  FLastOutput.Reshape(Output);
  FLastBackpropagade.Reshape(Input);
  FActivatedGradients.Reshape(Output);
end;

end.
