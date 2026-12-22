unit Ned.Node;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation, FMX.Objects, FMX.Layouts,
  Ned.Node.Pin,
  Ned.Types,
  Spring.Collections, Data.Bind.EngExt, Fmx.Bind.DBEngExt,
  Data.Bind.Components,
  FMX.ListBox,
  FMX.NumberBox,
  Ned.Ui.ArrayInput, FMX.Effects;

type
  TNode = class;
  TPinPressedEvent = procedure(Sender: TNode; Pin: TPin) of object;

  TNode = class(TFrame)
    titleRect: TRectangle;
    bgRect: TRectangle;
    Title: TText;
    lPinsLeft: TLayout;
    lPinsRight: TLayout;
    lContent: TLayout;
    ShadowEffect1: TShadowEffect;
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
    function GetInputPins: IEnumerable<TPin>;
    function GetOutputPins: IEnumerable<TPin>;
  protected
    procedure PlaceControl(AControl: TControl);
    procedure AddLabel(const AText: string);
    procedure AddPin(const ATitle: string; ADirection: TPinDirection);
    function AddComboBox(const ATitle: string; const Values: TArray<string>): TComboBox;
    function AddNumberBox(const ATitle: string; AMin, AMax, ADefault: Integer): TNumberBox;
    function AddArrayInput(const ATitle: string; ADefault: TArray<Integer>): TArrayInput;
    procedure UpdateSize;
    procedure SetParent(const Value: TFmxObject); override;
  public
    constructor Create(Owner: TComponent); override;
    destructor Destroy; override;
    procedure StoreTo(AData: TNodeData); virtual;
    procedure LoadFrom(AData: TNodeData); virtual;
    property ID: string read GetID write FID;
    property IsSelected: Boolean read FIsSelected write SetIsSelected;
    property OnPinPressed: TPinPressedEvent read FOnPinPressed write FOnPinPressed;
    property Pins: IReadOnlyCollection<TPin> read GetPins;
    property InputPins: IEnumerable<TPin> read GetInputPins;
    property OutputPins: IEnumerable<TPin> read GetOutputPins;
    property Pin[const AID: string]: TPin read GetPin;
    { Public declarations }
  end;

  TNodeClass = class of TNode;

implementation

uses
  Ned.Theme,
  Ned.Utils,
  FMX.Text;

const
  CNormalOutline = $FF45484E;

{$R *.fmx}

function TNode.AddArrayInput(const ATitle: string;
  ADefault: TArray<Integer>): TArrayInput;
begin
  AddLabel(ATitle);
  Result := TArrayInput.Create(Self);
  Result.Values := ADefault;
  PlaceControl(Result);
end;

function TNode.AddComboBox(const ATitle: string; const Values: TArray<string>): TComboBox;
begin
  AddLabel(ATitle);
  Result := TComboBox.Create(Self);
  Result.Items.AddStrings(Values);
  Result.ItemIndex := 0;
  PlaceControl(Result);
end;

procedure TNode.AddLabel(const AText: string);
var
  LText: TText;
begin
  LText := TText.Create(Self);
  LText.Text := AText;
  LText.HitTest := False;
  LText.AutoSize := True;
  LText.Color := TAlphaColors.White;// $FFC8CDD5;
  PlaceControl(LText);
end;

function TNode.AddNumberBox(const ATitle: string; AMin, AMax, ADefault: Integer): TNumberBox;
begin
  AddLabel(ATitle);
  Result := TNumberBox.Create(Self);
  Result.Min := AMin;
  Result.Max := AMax;
  Result.ValueType := TNumValueType.Integer;
  Result.Value := ADefault;
  PlaceControl(Result);
end;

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

function TNode.GetInputPins: IEnumerable<TPin>;
begin
  Result := Pins.Where(
    function(const Item: TPin): Boolean
    begin
      Result := Item.Direction = pdInput;
    end
  );
end;

function TNode.GetOutputPins: IEnumerable<TPin>;
begin
  Result := Pins.Where(
    function(const Item: TPin): Boolean
    begin
      Result := Item.Direction = pdOutput;
    end
  );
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

procedure TNode.PlaceControl(AControl: TControl);
begin
  AControl.Position.Y := lContent.ControlsCount * 100;
  AControl.Align := TAlignLayout.Top;
  AControl.Parent := lContent;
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
    bgRect.Stroke.Color := CNormalOutline;
    bgRect.Stroke.Thickness := 1;
    titleRect.Stroke.Color := CNormalOutline;
    titleRect.Stroke.Thickness := 1;
  end;
end;

procedure TNode.SetParent(const Value: TFmxObject);
begin
  inherited;
  UpdateSize;
end;

procedure TNode.StoreTo(AData: TNodeData);
begin
  AData.ID := ID;
  AData.Position := Position.Point;
end;

procedure TNode.UpdateSize;
var
  i: Integer;
  LSize: Single;
const
  CDefaultPadding = 4;
begin
  LSize := CDefaultPadding;
  for i := 0 to Pred(lContent.ControlsCount) do
  begin
    LSize := LSize + lContent.Controls[i].Height + lContent.Controls[i].Margins.Height;
  end;

  LSize := LSize - lContent.Height;
  if LSize > 0 then
    Height := Height + LSize;
end;

end.
