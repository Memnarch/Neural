unit Ned.NodeView.Storage;

interface

uses
  Ned.NodeView,
  Ned.Project,
  Spring.Collections,
  Ned.Node,
  Ned.Types;

type
  TNodeViewStorage = class
  private
    FClasses: IBidiDictionary<TNodeClass, TNodeDataClass>;
  public
    constructor Create;
    procedure LoadView(AView: TNodeView; AProject: TNedProject);
    procedure SaveView(AView: TNodeView; AProject: TNedProject);
    procedure RegisterClass(ANode: TNodeClass; AData: TNodeDataClass);
  end;

implementation

uses
  Ned.Node.Connection;

{ TNodeViewStorage }

constructor TNodeViewStorage.Create;
begin
  inherited Create;
  FClasses := TCollections.CreateBidiDictionary<TNodeClass, TNodeDataClass>;
end;

procedure TNodeViewStorage.LoadView(AView: TNodeView; AProject: TNedProject);
var
  LNodes: IDictionary<string, TNode>;
  LNodeData: TNodeData;
  LNode: TNode;
  LConnectionData: TNodeConnectionData;
begin
  AView.Clear;
  LNodes := TCollections.CreateDictionary<string, TNode>();
  for LNodeData in AProject.Nodes do
  begin
    LNode := FClasses.Inverse[TNodeDataClass(LNodeData.ClassType)].Create(nil);
    LNode.LoadFrom(LNodeData);
    AView.AddNode(LNode);
    LNodes[LNode.ID] := LNode;
  end;

  for LConnectionData in AProject.Connections do
    AView.Connect(LNodes[LConnectionData.FromNode].Pin[LConnectionData.FromPin], LNodes[LConnectionData.ToNode].Pin[LConnectionData.ToPin]);
end;

procedure TNodeViewStorage.RegisterClass(ANode: TNodeClass; AData: TNodeDataClass);
begin
  FClasses[ANode] := AData;
end;

procedure TNodeViewStorage.SaveView(AView: TNodeView; AProject: TNedProject);
var
  LData: TNodeData;
  LNode: TNode;
  LConnectionData: TNodeConnectionData;
  LConnection: TNodeConnection;
begin
  for LNode in AView.Nodes do
  begin
    LData := FClasses[TNodeClass(LNode.ClassType)].Create();
    AProject.Nodes.Add(LData);
    LNode.StoreTo(LData);
  end;

  for LConnection in AView.Connections do
  begin
    LConnectionData := TNodeConnectionData.Create();
    LConnectionData.FromNode := LConnection.FromNode.ID;
    LConnectionData.FromPin := LConnection.FromPin.ID;
    LConnectionData.ToNode := LConnection.ToNode.ID;
    LConnectionData.ToPin := LConnection.ToPin.ID;
    AProject.Connections.Add(LConnectionData);
  end;

end;

end.
