unit Ned.Types;

interface

uses
  System.Classes,
  System.Types,
  Xml.XMLIntf;

type
  TStorageData = class(TPersistent)
    procedure LoadProperties(const ANode: IXMLNode); virtual; abstract;
    procedure StoreProperties(const ANode: IXMLNode); virtual; abstract;
  end;

  TIDData = class(TStorageData)
  private
    FID: string;
  public
    constructor Create; virtual;
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    procedure Assign(Source: TPersistent); override;
    property ID: string read FID write FID;
  end;

  TNodeConnectionData = class(TStorageData)
  private
    FToNode: string;
    FFromPin: string;
    FFromNode: string;
    FToPin: string;
  public
    procedure Assign(Source: TPersistent); override;
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    property FromNode: string read FFromNode write FFromNode;
    property FromPin: string read FFromPin write FFromPin;
    property ToNode: string read FToNode write FToNode;
    property ToPin: string read FToPin write FToPin;
  end;

  TNodeData = class(TIDData)
  private
    FPosition: TPointF;
  public
    procedure LoadProperties(const ANode: IXMLNode); override;
    procedure StoreProperties(const ANode: IXMLNode); override;
    procedure Assign(Source: TPersistent); override;
    property Position: TPointF read FPosition write FPosition;
  end;

  TNodeDataClass = class of TNodeData;

implementation

uses
  System.SysUtils;

{ TIDObject }

procedure TIDData.Assign(Source: TPersistent);
begin
  FID := (Source as TIDData).FId;
end;

constructor TIDData.Create;
begin
  inherited;
end;

procedure TIDData.LoadProperties(const ANode: IXMLNode);
begin
  ID := ANode.Attributes['Id'];
end;

procedure TIDData.StoreProperties(const ANode: IXMLNode);
begin
  ANode.Attributes['Id'] := ID;
end;

{ TNodeConnectionData }

procedure TNodeConnectionData.Assign(Source: TPersistent);
var
  LSource: TNodeConnectionData;
begin
  inherited;
  LSource := Source as TNodeConnectionData;
  FFromNode := LSource.FFromNode;
  FFromPin := LSource.FFromPin;
  FToNode := LSource.FToNode;
  FToPin := LSource.FToPin;
end;

procedure TNodeConnectionData.LoadProperties(const ANode: IXMLNode);
begin
  FFromNode := ANode.Attributes['FromNode'];
  FFromPin := ANode.Attributes['FromPin'];
  FToNode := ANode.Attributes['ToNode'];
  FToPin := ANode.Attributes['ToPin'];
end;

procedure TNodeConnectionData.StoreProperties(const ANode: IXMLNode);
begin
  ANode.Attributes['FromNode'] := FFromNode;
  ANode.Attributes['FromPin'] := FFromPin;
  ANode.Attributes['ToNode'] := FToNode;
  ANode.Attributes['ToPin'] := FToPin;
end;

{ TNodeData }

procedure TNodeData.Assign(Source: TPersistent);
begin
  inherited;
  FPosition := (Source as TNodeData).FPosition;
end;

procedure TNodeData.LoadProperties(const ANode: IXMLNode);
begin
  inherited;
  with ANode.ChildNodes['Position'] do
  begin
    FPosition.X := StrToFloat(Attributes['X'], TFormatSettings.Invariant);
    FPosition.Y := StrToFloat(Attributes['Y'], TFormatSettings.Invariant);
  end;
end;

procedure TNodeData.StoreProperties(const ANode: IXMLNode);
begin
  inherited;
  with ANode.AddChild('Position') do
  begin
    Attributes['X'] :=FloatToStr(FPosition.X, TFormatSettings.Invariant);
    Attributes['Y'] := FloatToStr(FPosition.Y, TFormatSettings.Invariant);
  end;
end;

initialization
  RegisterClass(TNodeData);

end.
