unit Ned.Project;

interface

uses
  Xml.XMLIntf,
  Ned.Types,
  Spring.Collections,
  System.Classes;

type


  TNedProject = class
  private
    FNodes: IList<TNodeData>;
    FConnections: IList<TNodeConnectionData>;
    function GetNodeOutputs(ANode: TNodeData): IEnumerable<TNodeConnectionData>;
    function GetNodeById(const ID: string): TNodeData;
  protected
    procedure InternalLoad(const ARoot: IXMLNode);
    procedure InternalSave(const ARoot: IXMLNode);
  public
    constructor Create;
    procedure LoadFromStream(const AStream: TStream);
    procedure LoadFromFile(const AFile: string);
    procedure SaveToStream(const AStream: TStream);
    procedure SaveToFile(const AFile: string);
    property Nodes: IList<TNodeData> read FNodes;
    property Connections: IList<TNodeConnectionData> read FConnections;
    property NodeOutputs[ANode: TNodeData]: IEnumerable<TNodeConnectionData> read GetNodeOutputs;
    property NodeById[const ID: string]: TNodeData read GetNodeById;
  end;

implementation

uses
  System.SysUtils,
  Xml.XMLDoc;

const
  CRoot = 'NedProject';

{ TNedProject }

constructor TNedProject.Create;
begin
  inherited;
  FNodes := TCollections.CreateObjectList<TNodeData>();
  FConnections := TCollections.CreateObjectList<TNodeConnectionData>();
end;

function TNedProject.GetNodeById(const ID: string): TNodeData;
begin
  for Result in FNodes do
    if Result.ID = ID then
      Exit;
  Result := nil;
end;

function TNedProject.GetNodeOutputs(
  ANode: TNodeData): IEnumerable<TNodeConnectionData>;
begin
  Result := FConnections.Where(
    function(const Item: TNodeConnectionData): Boolean
    begin
      Result := Item.FromNode = ANode.ID;
    end
  )
end;

procedure TNedProject.InternalLoad(const ARoot: IXMLNode);
var
  LItems: IXMLNodeList;
  LNode: IXMLNode;
  i: Integer;
  LClass: TPersistentClass;
  LNodeData: TNodeData;
  LConnection: IXMLNode;
  LConnectionData: TNodeConnectionData;
begin
  LItems := ARoot.ChildNodes['Nodes'].ChildNodes;
  for i := 0 to Pred(LItems.Count) do
  begin
    LNode := LItems[i];
    LClass := GetClass(LNode.LocalName);
    if LClass.InheritsFrom(TNodeData) then
    begin
      LNodeData := TNodeDataClass(LClass).Create();
      FNodes.Add(LNodeData);
      LNodeData.LoadProperties(LNode)
    end;
  end;

  LItems := ARoot.ChildNodes['Connections'].ChildNodes;
  for i := 0 to Pred(LItems.Count) do
  begin
    LConnection := LItems[i];
    LConnectionData := TNodeConnectionData.Create();
    FConnections.Add(LConnectionData);
    LConnectionData.LoadProperties(LConnection);
  end;
end;

procedure TNedProject.InternalSave(const ARoot: IXMLNode);
var
  LItems: IXMLNode;
  LNode: TNodeData;
  LConnection: TNodeConnectionData;
begin
  LItems := ARoot.AddChild('Nodes');
  for LNode in FNodes do
    LNode.StoreProperties(LItems.AddChild(LNode.ClassName));

  LItems := ARoot.AddChild('Connections');
  for LConnection in FConnections do
    LConnection.StoreProperties(LItems.AddChild('Connection'));
end;

procedure TNedProject.LoadFromFile(const AFile: string);
var
  LFile: TFileStream;
begin
  LFile := TFileStream.Create(AFile, fmOpenRead);
  try
    LoadFromStream(LFile);
  finally
    LFile.Free;
  end;
end;

procedure TNedProject.LoadFromStream(const AStream: TStream);
var
  LDoc: IXMLDocument;
begin
  LDoc := NewXMLDocument();
  LDoc.LoadFromStream(AStream);
  InternalLoad(LDoc.ChildNodes[CRoot]);
end;

procedure TNedProject.SaveToFile(const AFile: string);
var
  LFile: TFileStream;
begin
  LFile := TFileStream.Create(AFile, fmCreate);
  try
    SaveToStream(LFile);
  finally
    LFile.Free;
  end;
end;

procedure TNedProject.SaveToStream(const AStream: TStream);
var
  LDoc: IXMLDocument;
begin
  LDoc := NewXMLDocument();
  LDoc.Options := LDoc.Options + [doNodeAutoIndent];
  InternalSave(LDoc.AddChild(CRoot));
  LDoc.SaveToStream(AStream);
end;

end.
