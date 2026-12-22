unit Ned.Neural.Nodes;

interface

uses
  Ned.Node,
  FMX.ListBox,
  System.Classes,
  Ned.Types,
  FMX.NumberBox,
  Ned.Ui.ArrayInput;

type
  TLayerNode = class(TNode)
  private
    FActivation: TComboBox;
    FInitialization: TComboBox;
  public
    constructor Create(AOwner: TComponent); override;
    procedure StoreTo(AData: TNodeData); override;
    procedure LoadFrom(AData: TNodeData); override;
  end;

  TDenseNode = class(TLayerNode)
  private
    FSize: TNumberBox;
  public
    constructor Create(AOwner: TComponent); override;
    procedure LoadFrom(AData: TNodeData); override;
    procedure StoreTo(AData: TNodeData); override;
  end;

  TPoolingNode = class(TNode)
  public
    constructor Create(AOwner: TComponent); override;
  end;

  TConvolutionNode = class(TLayerNode)
  private
    FFilters: TNumberBox;
    FKernelSize: TNumberBox;
  public
    constructor Create(AOwner: TComponent); override;
    procedure LoadFrom(AData: TNodeData); override;
    procedure StoreTo(AData: TNodeData); override;
  end;

  TStartNode = class(TNode)
  private
    FShape: TArrayInput;
  public
    constructor Create(AOwner: TComponent); override;
    procedure LoadFrom(AData: TNodeData); override;
    procedure StoreTo(AData: TNodeData); override;
  end;

implementation

uses
  Ned.Neural.Types,
  Ned.Node.Pin;

{ TLayerNode }

constructor TLayerNode.Create(AOwner: TComponent);
begin
  inherited;
  AddPin('In', pdInput);
  AddPin('Out', pdOutput);
  FActivation := AddComboBox('Activation:', ['ReLu', 'Sigmoid']);
  FInitialization := AddComboBox('Initialization:', ['HeUniform', 'Random', 'Ones']);
end;

procedure TLayerNode.LoadFrom(AData: TNodeData);
begin
  inherited;
  with AData as TLayerData do
  begin
    FActivation.ItemIndex := Ord(Activation);
    FInitialization.ItemIndex := Ord(Init);
  end;
end;

procedure TLayerNode.StoreTo(AData: TNodeData);
begin
  inherited;
  with AData as TLayerData do
  begin
    Activation := TActivationKind(FActivation.ItemIndex);
    Init := TInitializerKind(FInitialization.ItemIndex);
  end;
end;

{ TDenseNode }

constructor TDenseNode.Create(AOwner: TComponent);
begin
  inherited;
  Title.Text := 'Dense Layer';
  titleRect.Fill.Color := $FF6A4C93;
  FSize := AddNumberBox('Size:', 1, 1024, 1);
end;

procedure TDenseNode.LoadFrom(AData: TNodeData);
begin
  inherited;
   with AData as TDenseLayerData do
    FSize.Value := Size;
end;

procedure TDenseNode.StoreTo(AData: TNodeData);
begin
  inherited;
  with AData as TDenseLayerData do
    Size := Trunc(FSize.Value);
end;

{ TPoolingNode }

constructor TPoolingNode.Create(AOwner: TComponent);
begin
  inherited;
  Title.Text := 'Pooling Layer';
  titleRect.Fill.Color := $FF28748A;
  AddPin('In', pdInput);
  AddPin('Out', pdOutput);
end;

{ TConvolutionNode }

constructor TConvolutionNode.Create(AOwner: TComponent);
begin
  inherited;
  Title.Text := 'Convolution Layer';
  titleRect.Fill.Color := $FF2B5B84;
  FFilters := AddNumberBox('Filters:', 1, 1024, 1);
  FKernelSize := AddNumberBox('Kernel-Size:', 1, 128, 3);
end;

procedure TConvolutionNode.LoadFrom(AData: TNodeData);
begin
  inherited;
  with AData as TConvolutionLayerData do
  begin
    FFilters.Value := Filters;
    FKernelSize.Value := KernelSize;
  end;
end;

procedure TConvolutionNode.StoreTo(AData: TNodeData);
begin
  inherited;
  with AData as TConvolutionLayerData do
  begin
    Filters := Trunc(FFilters.Value);
    KernelSize := Trunc(FKernelSize.Value);
  end;
end;

{ TStartNode }

constructor TStartNode.Create(AOwner: TComponent);
begin
  inherited;
  Title.Text := 'Network Start';
  AddPin('Out', pdOutput);
  FShape := AddArrayInput('Inputshape:', [1]);
end;

procedure TStartNode.LoadFrom(AData: TNodeData);
begin
  inherited;
  FShape.Values := (AData as TStartNodeData).Shape;
  titleRect.Fill.Color := $FF2E7D5B;
end;

procedure TStartNode.StoreTo(AData: TNodeData);
begin
  inherited;
  (AData as TStartNodeData).Shape := FShape.Values;
end;

end.
