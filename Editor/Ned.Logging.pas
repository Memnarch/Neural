unit Ned.Logging;

interface

type
  TLogKind = (lkMessage, lkWarn, lkError);
  TLogEventHandler = reference to procedure(AKind: TLogKind; const AMessage: string);

  TLogger = record
  private
    FEvent: TLogEventHandler;
    procedure InternalLog(const AKind: TLogKind; const AMessage: string);
  public
    class operator Implicit(const AHandler: TLogEventHandler): TLogger;
    procedure Info(const AText: string);
    procedure Warning(const AText: string);
    procedure Error(const AText: string);
  end;

implementation

{ TLogger }

procedure TLogger.Error(const AText: string);
begin
  InternalLog(lkError, AText);
end;

class operator TLogger.Implicit(const AHandler: TLogEventHandler): TLogger;
begin
  Result.FEvent := AHandler;
end;

procedure TLogger.Info(const AText: string);
begin
  InternalLog(lkMessage, AText);
end;

procedure TLogger.InternalLog(const AKind: TLogKind; const AMessage: string);
begin
  if Assigned(FEvent) then
    FEvent(AKind, AMessage);
end;

procedure TLogger.Warning(const AText: string);
begin
  InternalLog(lkWarn, AText);
end;

end.
