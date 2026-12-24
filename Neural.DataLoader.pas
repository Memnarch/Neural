unit Neural.DataLoader;

interface

uses
  Spring.Collections;

type
  TDataSet = record
    Data: TArray<TArray<Single>>;
    Expected: TArray<TArray<Single>>;
    class operator Add(const ALeft, ARight: TDataSet): TDataSet;
  end;

  TDataLoader = class
  public
    function Execute: TDataSet; virtual; abstract;
  end;

  TMultiDataLoader = class(TDataLoader)
  private
    FLoaders: IList<TDataLoader>;
  public
    constructor Create(const ALoaders: TArray<TDataLoader>);
    function Execute: TDataSet; override;
  end;

implementation

{ TMultiDataLoader }

constructor TMultiDataLoader.Create(const ALoaders: TArray<TDataLoader>);
begin
  inherited Create();
  FLoaders := TCollections.CreateObjectList<TDataLoader>(ALoaders);
end;

function TMultiDataLoader.Execute: TDataSet;
var
  LLoader: TDataLoader;
begin
  Result := Default(TDataSet);
  for LLoader in FLoaders do
    Result := Result + LLoader.Execute();
end;

{ TDataSet }

class operator TDataSet.Add(const ALeft, ARight: TDataSet): TDataSet;
begin
  Result.Data := ALeft.Data + ARight.Data;
  Result.Expected := ALeft.Expected + ARight.Expected;
end;

end.
