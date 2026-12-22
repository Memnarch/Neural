unit Ned.Ui.ArrayInput;

interface

uses
  FMX.Edit,
  System.SysUtils;

type
  TArrayInput = class(TEdit)
  private
    function GetValues: TArray<Integer>;
    procedure SetValues(const Value: TArray<Integer>);
  public
    property Values: TArray<Integer> read GetValues write SetValues;
  end;

implementation

uses
  System.StrUtils,
  Ned.Utils;

{ TArrayInput }

function TArrayInput.GetValues: TArray<Integer>;
begin
  Result := StringToArray(Text);
end;

procedure TArrayInput.SetValues(const Value: TArray<Integer>);
begin
  Text := ArrayToString(Value);
end;

end.
