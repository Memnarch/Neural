unit Neural.DataLoader.Images;

interface

uses
  Neural,
  Neural.DataLoader,
  System.Types;

type
  TImageDataLoader = class(TDataLoader)
  private
    FPath: string;
    FMask: string;
    FMax: Integer;
    FExpected: TArray<Single>;
  public
    constructor Create(const APath, AMask: string; AExpected: TArray<Single>; AMax: Integer = -1);
    function Execute: TDataSet; override;
  end;

implementation

uses
  System.IOUtils,
  Neural.Image;

{ TImageDataLoader }

constructor TImageDataLoader.Create(const APath, AMask: string; AExpected: TArray<Single>; AMax: Integer);
begin
  inherited Create();
  FPath := APath;
  FMask := AMask;
  FExpected := AExpected;
  FMax := AMax;
end;

function TImageDataLoader.Execute: TDataSet;
var
  LFiles: TStringDynArray;
  i: Integer;
  LImage: TNeuralImage;
begin
  LFiles := TDirectory.GetFiles(FPath, FMask);
  if (FMax > 0) and (Length(LFiles) > FMax) then
    SetLength(LFiles, FMax);

  SetLength(Result.Data, Length(LFiles));
  SetLength(Result.Expected, Length(LFiles));

  LImage := TNeuralImage.Create();
  try
    for i := Low(LFiles) to High(LFiles) do
    begin
      LImage.LoadFromFile(LFiles[i]);
      Result.Data[i] := LImage.ToRGB().Flat;
      Result.Expected[i] := FExpected;
    end;
  finally
    LImage.Free;
  end;
end;

end.
