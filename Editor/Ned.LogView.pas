unit Ned.LogView;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants, 
  FMX.Types, FMX.Graphics, FMX.Controls, FMX.Forms, FMX.Dialogs, FMX.StdCtrls,
  FMX.Memo.Types, FMX.Controls.Presentation, FMX.ScrollBox, FMX.Memo,
  Ned.Logging;

type
  TLogView = class(TFrame)
    Log: TMemo;
  private
    { Private declarations }
  public
    { Public declarations }
    procedure Add(AKind: TLogKind; const AMessage: string);
  end;

implementation

{$R *.fmx}

{ TLogView }

procedure TLogView.Add(AKind: TLogKind; const AMessage: string);
begin
  Log.Lines.Add(AMessage);
end;

end.
