unit Ned.Main;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants,
  FMX.Types, FMX.Controls, FMX.Forms, FMX.Graphics, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation,
  Ned.NodeView;

type
  TForm1 = class(TForm)
    StyleBook1: TStyleBook;
  private
    { Private declarations }
    FView: TNodeView;
  public
    { Public declarations }
    constructor Create(Owner: TComponent); override;
  end;

var
  Form1: TForm1;

implementation

{$R *.fmx}

{ TForm1 }

constructor TForm1.Create(Owner: TComponent);
begin
  inherited;
  FView := TNodeView.Create(Self);
  FView.Align := TAlignLayout.Client;
  FView.Parent := Self;
end;

end.
