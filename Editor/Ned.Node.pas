unit Ned.Node;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation, FMX.Objects, FMX.Layouts,
  Ned.Node.Pin,
  Ned.Types,
  Spring.Collections;

type
  TNode = class;
  TPinPressedEvent = procedure(Sender: TNode; Pin: TPin) of object;

  TNode = class(TFrame)
    titleRect: TRectangle;
    bgRect: TRectangle;
    Title: TText;
    lPinsLeft: TLayout;
    lPinsRight: TLayout;
  private
    { Private declarations }
    FSelectionColor: TAlphaColor;
    FIsSelected: Boolean;
    FOnPinPressed: TPinPressedEvent;
    FID: string;
    FPins: IList<TPin>;
    procedure SetIsSelected(const Value: Boolean);
    procedure HandlePinPressed(Sender: TObject);
    function GetID: string;
    function GetPins: IReadOnlyCollection<TPin>;
    function GetPin(const AID: string): TPin;
  protected
    procedure AddPin(const ATitle: string; ADirection: TPinDirection);
  public
    constructor Create(Owner: TComponent); override;
    destructor Destroy; override;
    procedure StoreTo(AData: TNodeData); virtual;
    procedure LoadFrom(AData: TNodeData); virtual;
    property ID: string read GetID write FID;
    property IsSelected: Boolean read FIsSelected write SetIsSelected;
    property OnPinPressed: TPinPressedEvent read FOnPinPressed write FOnPinPressed;
    property Pins: IReadOnlyCollection<TPin> read GetPins;
    property Pin[const AID: string]: TPin read GetPin;
    { Public declarations }
  end;

  TNodeClass = class of TNode;

implementation

uses
  Ned.Theme,
  Ned.Utils;

{$R *.fmx}

procedure TNode.AddPin(const ATitle: string; ADirection: TPinDirection);
var
  LPin: TPin;
begin
  LPin := TPin.Create(Self);
  LPin.ID := HashString(ATitle + IntToStr(Ord(ADirection)));
  LPin.Align := TAlignLayout.Top;
  LPin.Direction := ADirection;
  LPin.Text1.Text := ATitle;
  LPin.OnPressed := HandlePinPressed;
  case ADirection of
    pdInput: LPin.Parent := lPinsLeft;
    pdOutput: LPin.Parent := lPinsRight;
  end;
  FPins.Add(LPin);
end;

constructor TNode.Create(Owner: TComponent);
begin
  inherited;
  Name := '';
  FPins := TCollections.CreateObjectList<TPin>(False);
  FSelectionColor := TTheme.GetSelectionColor(Self);
  AddPin('In', pdInput);
  AddPin('Out', pdOutput);
end;

destructor TNode.Destroy;
begin
  FPins.Clear;
  inherited;
end;

function TNode.GetID: string;
begin
  if FID = '' then
    FID := TGuid.NewGuid.ToString();
  Result := FID;
end;

function TNode.GetPin(const AID: string): TPin;
var
  LPin: TPin;
begin
  for LPin in FPins do
    if LPin.ID = AID then
      Exit(LPin);
  Result := nil;
end;

function TNode.GetPins: IReadOnlyCollection<TPin>;
begin
  Result := FPins;
end;

procedure TNode.HandlePinPressed(Sender: TObject);
begin
  if Assigned(FOnPinPressed) then
    FOnPinPressed(Self, Sender as TPin)
end;

procedure TNode.LoadFrom(AData: TNodeData);
begin
  FID := AData.ID;
  Position.Point := AData.Position;
end;

procedure TNode.SetIsSelected(const Value: Boolean);
begin
  FIsSelected := Value;
  if FIsSelected then
  begin
    bgRect.Stroke.Color := FSelectionColor;
    bgRect.Stroke.Thickness := 4;
    titleRect.Stroke.Color := FSelectionColor;
    titleRect.Stroke.Thickness := 4;
  end
  else
  begin
    bgRect.Stroke.Color := TAlphaColors.Black;
    bgRect.Stroke.Thickness := 1;
    titleRect.Stroke.Color := TAlphaColors.Black;
    titleRect.Stroke.Thickness := 1;
  end;
end;

procedure TNode.StoreTo(AData: TNodeData);
begin
  AData.ID := ID;
  AData.Position := Position.Point;
end;

end.
