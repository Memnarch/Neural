unit Ned.Neural.Types;

interface

uses
  Ned.Types,
  Xml.XMLIntf;

type
  TActivationKind = (akRelu, akSigmoid);
  TLossKind = (lkMSE, lkBCE);
  TInitializerKind = (ikHeUniform, ikRandom, ikOnes);

  TLayerData = class(TNodeData)
  private
    FInit: TInitializerKind;
    FActivation: TActivationKind;
  public
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    property Activation: TActivationKind read FActivation write FActivation;
    property Init: TInitializerKind read FInit write FInit;
  end;

  TDenseLayerData = class(TLayerData)
  private
    FSize: Integer;
  public
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    property Size: Integer read FSize write FSize;
  end;

  TPoolingLayerData = class(TNodeData)
  end;

  TConvolutionLayerData = class(TLayerData)
  private
    FFilters: Integer;
    FKernelSize: Integer;
  public
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    property Filters: Integer read FFilters write FFilters;
    property KernelSize: Integer read FKernelSize write FKernelSize;
  end;

  TStartNodeData = class(TNodeData)
  private
    FShape: TArray<Integer>;
  public
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    property Shape: TArray<Integer> read FShape write FShape;
  end;



implementation

uses
  System.Classes,
  Ned.Utils;

{ TLayerData }

procedure TLayerData.LoadProperties(const ANode: IXMLNode);
begin
  inherited;
  FActivation := ANode.Attributes['Activation'];
  FInit := ANode.Attributes['Initialization'];
end;

procedure TLayerData.StoreProperties(const ANode: IXMLNode);
begin
  inherited;
  ANode.Attributes['Activation'] := FActivation;
  ANode.Attributes['Initialization'] := FInit;
end;

{ TDenseLayerData }

procedure TDenseLayerData.LoadProperties(const ANode: IXMLNode);
begin
  inherited;
  FSize := ANode.Attributes['Size'];
end;

procedure TDenseLayerData.StoreProperties(const ANode: IXMLNode);
begin
  inherited;
  ANode.Attributes['Size'] := FSize;
end;

{ TConvolutionLayerData }

procedure TConvolutionLayerData.LoadProperties(const ANode: IXMLNode);
begin
  inherited;
  FFilters :=  ANode.Attributes['Filters'];
  FKernelSize := ANode.Attributes['KernelSize'];
end;

procedure TConvolutionLayerData.StoreProperties(const ANode: IXMLNode);
begin
  inherited;
  ANode.Attributes['Filters'] := FFilters;
  ANode.Attributes['KernelSize'] := FKernelSize;
end;

{ TStartNodeData }

procedure TStartNodeData.LoadProperties(const ANode: IXMLNode);
begin
  inherited;
  FShape := StringToArray(ANode.Attributes['Shape']);
end;

procedure TStartNodeData.StoreProperties(const ANode: IXMLNode);
begin
  inherited;
  ANode.Attributes['Shape'] := ArrayToString(FShape);
end;

initialization
  RegisterClass(TLayerData);
  RegisterClass(TDenseLayerData);
  RegisterClass(TConvolutionLayerData);
  RegisterClass(TPoolingLayerData);
  RegisterClass(TStartNodeData);

end.
