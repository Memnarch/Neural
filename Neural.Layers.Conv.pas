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
    FFilters: TArray<TNums>;
    FFilterGradients: TArray<TNums>;
    FBias: TArray<Single>;
    FBiasGradients: TArray<Single>;
    FActivatedGradients: TNums;
    FLastInput: TNums;
    FLastOutput: TNums;
    FLastBackpropagade: TNums;
    procedure ApplyKernel(X, Y, Z: Integer; const Input: PNums; Target: PSingle);
    procedure DeriveKernel(X, Y, Z, KernelIndex: Integer; AGradient: Single; const AOrigKernel: TNumView; var AKernelGradients: TNumView; const AInput, ATargetGradients: TNums);
    procedure RaiseInvalidShape;
  public
    constructor Create(AFilters: Integer; AKernelSize: TShape; const AActivation: TActivation; const AWeightInitializer: TInitializerFunc = nil); reintroduce;
    procedure Build; override;
    function FeedForward(const Input: TArray<Single>): TArray<Single>; override;
    function Backpropagade(const AGradients: TArray<Single>): TArray<Single>; override;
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
  i, k, f: Integer;
  LKernels: TNums;
  LKernel: TNumView;
  LInputRef, LKernelRef: System.PSingle;
begin
  LVal := FBias[Z];
  LKernels := FFilters[Z];
  for f := 0 to Pred(LKernels.Shape.Depth) do
  begin
    LKernel := LKernels.Select(f);
    for k := 0 to Pred(FKernelSize.Height)  do
    begin
      LInputRef := Input.Ref(X, k+Y, f);
      LKernelRef := LKernel.Ref(0, k);
      for i := 0 to Pred(FKernelSize.Width) do
        LVal := LVal + (LInputRef[i] * LKernelRef[i]);
    end;
  end;
  Target[X] := FActivation.Run(LVal);
end;

function TConv2D.Backpropagade(const AGradients: TArray<Single>): TArray<Single>;
var
  LGradients: TNums;
  f: Integer;
  LDerivedBias, LActivated: Single;
  i, k: Integer;
  LGradientRef, LOutputRef, LActivatedRef: System.PSingle;
begin
  LGradients := TNums.Create(FOutputShape, AGradients);

  for f := 0 to Pred(FFilterCount) do
  begin
    LDerivedBias := 0;
    for k := 0 to Pred(LGradients.Shape.Height) do
    begin
      LGradientRef := LGradients.Ref(0, k, f);
      LOutputRef := FLastOutput.Ref(0, k, f);
      LActivatedRef := FActivatedGradients.Ref(0, k, f);
      for i := 0 to Pred(LGradients.Shape.Width) do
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

  RunScheduled(FInputShape.Depth,
    procedure(Index: Integer)
    var
      LFilter, LFilterGradient: TNumView;
      LActivatedRef: System.PSingle;
      i, k, f: Integer;
      LDActivated: Single;
    begin
      for f := 0 to High(FFilters) do
      begin
        LFilter := FFilters[f].Select(Index);
        LFilterGradient := FFilterGradients[f].Select(Index);
        for k := 0 to Pred(LGradients.Shape.Height) do
        begin
          LActivatedRef := FActivatedGradients.Ref(0, k, f);
          for i := 0 to Pred(LGradients.Shape.Width) do
          begin
            LDActivated :=  LActivatedRef[i];
            if LDActivated <> 0 then
              DeriveKernel(i, k, f, Index, LDActivated, LFilter, LFilterGradient, FLastInput, FLastBackpropagade);
          end;
        end;
      end;
    end);

  for f := 0 to Pred(FFilterCount) do
    Optimizer(FFilters[f].Flat, FFilterGradients[f].Flat);

  Result := FLastBackpropagade.Flat;
end;

procedure TConv2D.Build;
var
  i: Integer;
begin
  inherited;
  if Length(FKernelSize) <> 2 then
    RaiseInvalidShape;
  SetLength(FFilters, FFilterCount);
  SetLength(FFilterGradients, FFilterCount);
  for i := Low(FFilters) to High(FFilters) do
  begin
    FFilters[i] := FWeightInitializer(FKernelSize + [InputShape.Depth]);
    FFilterGradients[i] := TNums.Create(FFilters[i].Shape);
  end;
  SetLength(FBias, FFilterCount);
  SetLength(FBiasGradients, FFilterCount);
  ZeroMemory(@FBias[0], FFilterCount * SizeOf(FBias[0]));
  FOutputShape := Copy(FInputShape);
  FOutputShape[0] := FInputShape[0] - Pred(FKernelSize[0]);
  FOutputShape[1] := FInputShape[1] - Pred(FKernelSize[1]);
  FOutputShape[2] := FFilterCount;
  FLastOutput.Reshape(FOutputShape);
  FLastBackpropagade.Reshape(FInputShape);
  FActivatedGradients.Reshape(FOutputShape);
end;

constructor TConv2D.Create(AFilters: Integer; AKernelSize: TShape;
  const AActivation: TActivation; const AWeightInitializer: TInitializerFunc);
begin
  inherited Create(AActivation, AWeightInitializer);
  FFilterCount := AFilters;
  FKernelSize := AKernelSize;
end;

procedure TConv2D.DeriveKernel(X, Y, Z, KernelIndex: Integer; AGradient: Single; const AOrigKernel: TNumView; var AKernelGradients: TNumView; const AInput, ATargetGradients: TNums);
var
  i, k: Integer;
  LInputRef, LTargetRef, LOrigKernelRef, LKernelGradientRef: System.PSingle;
  LGradient: Single;
begin
  for k := 0 to Pred(AOrigKernel.Shape.Height) do
  begin
    LInputRef := AInput.Ref(X, k+Y, KernelIndex);
    LTargetRef := ATargetGradients.Ref(X, Y+k, KernelIndex);
    LOrigKernelRef := AOrigKernel.Ref(0, k);
    LKernelGradientRef := AKernelGradients.Ref(0, k);
    for i := 0 to Pred(AKernelGradients.Shape.Width) do
    begin
      LGradient := LInputRef[i] * AGradient;
      LTargetRef[i] := LTargetRef[i] + LOrigKernelRef[i] * AGradient;
      LKernelGradientRef[i] := LKernelGradientRef[i] + LGradient;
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
      LTargetRef: System.PSingle;
    begin
      for k := 0 to Pred(FLastOutput.Shape.Height) do
      begin
        LTargetRef := FLastOutput.Ref(0, k, Index);
        for i := 0 to Pred(FLastOutput.Shape.Width) do
            ApplyKernel(i, k, Index, @FLastInput, LTargetRef);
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
