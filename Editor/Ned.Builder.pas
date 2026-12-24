unit Ned.Builder;

interface

uses
  Ned.Project,
  Neural.Network,
  Ned.Logging,
  System.SysUtils,
  Ned.Neural.Types,
  Ned.Types,
  Spring.Collections,
  Neural.Layers,
  Neural,
  Neural.Scheduler,
  Neural.Optimizer;


type
  TNetworkBuilder = class
  private
    FLogger: TLogger;
    function GetStartNode(AProject: TNedProject): TStartNodeData;
    function BuildLayers(const AProject: TNedProject; AStart: TStartNodeData): IList<TNeuralLayer>;
    function CreateLayer(const ANode: TNodeData): TNeuralLayer;
    function CreateDenseLayer(const ANode: TDenseLayerData): TNeuralLayer;
    function CreateConvolutionLayer(const ANode: TConvolutionLayerData): TNeuralLayer;
    function GetActivation(AKind: TActivationKind): TActivation;
    function GetInitializer(AKind: TInitializerKind): TInitializerFunc;
  public
    function Execute(const AProject: TNedProject; const AScheduler: IScheduler; AOptimizer: TOptimizerFunc): TNeuralNetwork;
    property Logger: TLogger read FLogger write FLogger;
  end;

  EBuilder = class(Exception)

  end;


implementation

uses
  Neural.Layers.Pooling,
  System.Types,
  Neural.Layers.Dense,
  Neural.Layers.Conv;

{ TNetworkBuilder }

function TNetworkBuilder.BuildLayers(const AProject: TNedProject;
  AStart: TStartNodeData): IList<TNeuralLayer>;
var
  LCurrent: TNodeData;
  LConnection: TNodeConnectionData;
begin
  Result := TCollections.CreateObjectList<TNeuralLayer>();
  LConnection := AProject.NodeOutputs[AStart].SingleOrDefault;
  while Assigned(LConnection) do
  begin
    LCurrent := AProject.NodeById[LConnection.ToNode];
    if not Assigned(LCurrent) then
    begin
      FLogger.Error('Broken connection linking to missing node ' + LConnection.ToNode);
      Exit;
    end;
    Result.Add(CreateLayer(LCurrent));
    LConnection := AProject.NodeOutputs[LCurrent].SingleOrDefault;
  end;
end;

function TNetworkBuilder.CreateConvolutionLayer(
  const ANode: TConvolutionLayerData): TNeuralLayer;
begin
  Result := TConv2D.Create(ANode.Filters, [ANode.KernelSize, ANode.KernelSize], GetActivation(ANode.Activation), GetInitializer(ANode.Init));
end;

function TNetworkBuilder.CreateDenseLayer(const ANode: TDenseLayerData): TNeuralLayer;
begin
  Result := TDenseLayer.Create(ANode.Size, GetActivation(ANode.Activation), GetInitializer(ANode.Init));
end;

function TNetworkBuilder.CreateLayer(const ANode: TNodeData): TNeuralLayer;
begin
  if ANode is TDenseLayerData then
    Result := CreateDenseLayer(TDenseLayerData(ANode))
  else if ANode is TConvolutionLayerData then
    Result := CreateConvolutionLayer(TConvolutionLayerData(ANode))
  else if ANode is TPoolingLayerData then
    Result := TMaxPoolingLayer.Create(TSize.Create(2, 2))
  else
    raise EBuilder.Create('Unexpected Nodeclass ' + ANode.ClassName);
end;

function TNetworkBuilder.Execute(const AProject: TNedProject; const AScheduler: IScheduler; AOptimizer: TOptimizerFunc): TNeuralNetwork;
var
  LStart: TStartNodeData;
  LLayers: IList<TNeuralLayer>;
begin
  Result := nil;
  try
    LStart := GetStartNode(AProject);
    if Assigned(LStart) then
    begin
      LLayers := BuildLayers(AProject, LStart);
      if LLayers.Any then
      begin
        Result := TNeuralNetwork.Create();
        Result.Scheduler := AScheduler;
        Result.Optimizer := AOptimizer;
        Result.Build(LStart.Shape, LLayers.ToArray);
        LLayers.ExtractRange(LLayers.ToArray);
      end
      else
        FLogger.Error('Network is empty');
    end;
  except
    on E: Exception do
    begin
      Result.Free;
      FLogger.Error(E.Message);
    end;
  end;
end;

function TNetworkBuilder.GetActivation(AKind: TActivationKind): TActivation;
begin
  case AKind of
    akRelu: Result := TActivation.Relu;
    akSigmoid: Result := TActivation.Sigmoid;
  end;
end;

function TNetworkBuilder.GetInitializer(AKind: TInitializerKind): TInitializerFunc;
begin
  case AKind of
    ikHeUniform: Result := TInitializers.HeUniform();
    ikRandom: Result := TInitializers.Random();
    ikOnes: Result := TInitializers.Ones();
  end;
end;

function TNetworkBuilder.GetStartNode(AProject: TNedProject): TStartNodeData;
var
  LStarts: IEnumerable<TStartNodeData>;
begin
  Result := nil;
  LStarts := AProject.Nodes.Where(
    function(const Item: TNodeData): Boolean
    begin
      Result := Item is TStartNodeData;
    end
  ) as IEnumerable<TStartNodeData>;

  case LStarts.Count of
    0: FLogger.Error('No StartNode found');
    1: Result := LStarts.Single;
  else
    FLogger.Error('More than one StartNode exists.');
  end;
end;

end.
