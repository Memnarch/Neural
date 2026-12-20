unit Ned.Node;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation, FMX.Objects, FMX.Layouts,
  Ned.Node.Pin;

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
    procedure SetIsSelected(const Value: Boolean);
    procedure HandlePinPressed(Sender: TObject);
  protected
    procedure AddPin(const ATitle: string; ADirection: TPinDirection);
  public
    constructor Create(Owner: TComponent); override;
    property IsSelected: Boolean read FIsSelected write SetIsSelected;
    property OnPinPressed: TPinPressedEvent read FOnPinPressed write FOnPinPressed;
    { Public declarations }
  end;

implementation

uses
  Ned.Theme;

{$R *.fmx}

procedure TNode.AddPin(const ATitle: string; ADirection: TPinDirection);
var
  LPin: TPin;
begin
  LPin := TPin.Create(Self);
  LPin.Align := TAlignLayout.Top;
  LPin.Direction := ADirection;
  LPin.Text1.Text := ATitle;
  LPin.OnPressed := HandlePinPressed;
  case ADirection of
    pdLeft: LPin.Parent := lPinsLeft;
    pdRight: LPin.Parent := lPinsRight;
  end;
end;

constructor TNode.Create(Owner: TComponent);
begin
  inherited;
  Name := '';
  FSelectionColor := TTheme.GetSelectionColor(Self);
  AddPin('In', pdLeft);
  AddPin('Out', pdRight);
end;

procedure TNode.HandlePinPressed(Sender: TObject);
begin
  if Assigned(FOnPinPressed) then
    FOnPinPressed(Self, Sender as TPin)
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

end.
