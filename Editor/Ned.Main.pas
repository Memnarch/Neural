unit Ned.Main;

interface

uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants,
  FMX.Types, FMX.Controls, FMX.Forms, FMX.Graphics, FMX.Dialogs, FMX.StdCtrls,
  FMX.Controls.Presentation,
  Ned.NodeView,
  Ned.NodeView.Storage, System.Actions, FMX.ActnList, FMX.Menus, FMX.Edit,
  Ned.LogView,
  Neural.Network,
  Ned.Logging,
  Ned.TrainingChart,
  Neural.Trainer,
  Neural,
  Neural.DataLoader,
  Neural.Optimizer;

type
  TNedMain = class(TForm)
    StyleBook1: TStyleBook;
    ActionList1: TActionList;
    actOpen: TAction;
    actSave: TAction;
    actSaveAs: TAction;
    odOpen: TOpenDialog;
    sdSave: TSaveDialog;
    actNew: TAction;
    MenuBar1: TMenuBar;
    MenuItem1: TMenuItem;
    MenuItem3: TMenuItem;
    MenuItem4: TMenuItem;
    MenuItem5: TMenuItem;
    MenuItem6: TMenuItem;
    MenuItem7: TMenuItem;
    actExit: TAction;
    ToolBar1: TToolBar;
    Network: TMenuItem;
    actTrain: TAction;
    MenuItem2: TMenuItem;
    pnlBottom: TPanel;
    procedure FormClose(Sender: TObject; var Action: TCloseAction);
    procedure actSaveExecute(Sender: TObject);
    procedure actOpenExecute(Sender: TObject);
    procedure actSaveAsExecute(Sender: TObject);
    procedure actNewExecute(Sender: TObject);
    procedure actExitExecute(Sender: TObject);
    procedure actTrainExecute(Sender: TObject);
  private
    { Private declarations }
    FView: TNodeView;
    FLog: TLogView;
    FTrainingView: TTrainingChart;
    FCurrentFile: string;
    FNetwork: TNeuralNetwork;
    FIsTraining: Boolean;
    FTestDataLoader: TDataLoader;
    FValidationDataLoader: TDataLoader;
    function CreateStorage: TNodeViewStorage;
    procedure SaveToFile(const AFile: string);
    procedure LoadFromFile(const AFile: string);
    function RebuildNetwork: Boolean;
    procedure BeginTraining;
    procedure EndTraining;
    procedure TrainingProgress(const AEpoch: Integer; ALoss, ADataLoss, AAccuracy: Single);
    procedure AsyncLog(AKind: TLogKind; const AMessage: string);
  public
    { Public declarations }
    constructor Create(Owner: TComponent); override;
  end;

var
  NedMain: TNedMain;

implementation

uses
  Ned.Project,
  Ned.Node,
  Ned.Types,
  System.IOUtils,
  Ned.Neural.Nodes,
  Ned.Neural.Types,
  Ned.Builder,
  Neural.DataLoader.Images,
  Neural.Scheduler.Threaded;

{$R *.fmx}

const
  CAutoSave = 'AutoSave.npf';

//some fixed folders for now
const
  CCatDogTestData = 'S:\LLM-Training\dog-cat-full-dataset-master\dog-cat-full-dataset-master\data\train\';
  CCatFolder = CCatDogTestData + '\cats\';
  CDogFolder = CCatDogTestData + '\dogs\';

  CValidationData = 'S:\LLM-Training\dog-cat-full-dataset-master\dog-cat-full-dataset-master\data\test';
  CValidationCatFolder = CValidationData + '\cats\';
  CValidationDogFolder = CValidationData + '\dogs\';

{ TForm1 }

procedure TNedMain.actExitExecute(Sender: TObject);
begin
  Self.Close;
end;

procedure TNedMain.actNewExecute(Sender: TObject);
begin
  FView.Clear;
  FView.AddNode(TStartNode.Create(nil));
end;

procedure TNedMain.actOpenExecute(Sender: TObject);
begin
  if odOpen.Execute then
  begin
    FCurrentFile := odOpen.FileName;
    LoadFromFile(FCurrentFile);
  end;
end;

procedure TNedMain.actSaveAsExecute(Sender: TObject);
begin
  if sdSave.Execute then
  begin
    FCurrentFile := sdSave.FileName;
    SaveToFile(FCurrentFile);
  end;
end;

procedure TNedMain.actSaveExecute(Sender: TObject);
begin
  if FCurrentFile = '' then
    actSaveAs.Execute
  else
  SaveToFile(FCurrentFile);
end;

procedure TNedMain.actTrainExecute(Sender: TObject);
begin
  if RebuildNetwork then
  begin
    BeginTraining;
    TThread.CreateAnonymousThread(
      procedure
      var
        LTrainer: TNetworkTrainer;
        LTestData, LValidationData: TDataSet;
      begin
        try
          AsyncLog(lkMessage, 'Loading Data');
          LTestData := FTestDataLoader.Execute();
          LValidationData := FValidationDataLoader.Execute();
          AsyncLog(lkMessage, 'Loading done');
          LTrainer := TNetworkTrainer.Create(TLoss.BinaryCrossEntropy);
          try
            LTrainer.OnEpochProgression :=  procedure(ACurrentEpoche: Integer; const ALoss: Single)
                                            var
                                              LDataLoss, LAccuracy: Single;
                                            begin
                                              LTrainer.Validation(FNetwork, LValidationData.Data, LValidationData.Expected, LDataLoss, LAccuracy);
                                              TThread.Synchronize(nil,
                                                procedure
                                                begin
                                                  TrainingProgress(ACurrentEpoche, ALoss, LDataLoss, LAccuracy);
                                                end
                                              )
                                            end;
            LTrainer.Train(FNetwork, LTestData.Data, LTestData.Expected, 15);
          finally
            LTrainer.Free;
          end;
        finally
          TThread.Synchronize(nil, EndTraining);
        end;
      end
    ).Start;
  end;
end;

procedure TNedMain.AsyncLog(AKind: TLogKind; const AMessage: string);
begin
  TThread.Synchronize(nil,
    procedure
    begin
      FLog.Add(AKind, AMessage);
    end
  )
end;

procedure TNedMain.BeginTraining;
begin
  FLog.Add(lkMessage, 'Start training');
  FIsTraining := True;
  actTrain.Enabled := False;
end;

constructor TNedMain.Create(Owner: TComponent);
begin
  inherited;
  FLog := TLogView.Create(Self);
  FLog.Align := TAlignLayout.Left;
  FLog.Parent := pnlBottom;
  FTrainingView := TTrainingChart.Create(Self);
  FTrainingView.Align := TAlignLayout.Client;
  FTrainingView.Parent := pnlBottom;
  FView := TNodeView.Create(Self);
  FView.Align := TAlignLayout.Client;
  FView.Parent := Self;
  FView.RegisterNodeClass('Convolution Layer', TConvolutionNode);
  FView.RegisterNodeClass('Dense Layer', TDenseNode);
  FView.RegisterNodeClass('Pooling Layer', TPoolingNode);
  FView.RegisterNodeClass('Network Start', TStartNode);

  FTestDataLoader := TMultiDataLoader.Create([
    TImageDataLoader.Create(CCatFolder, '*.jpg', [1, 0], 1024),
    TImageDataLoader.Create(CDogFolder, '*.jpg', [0, 1], 1024)
  ]);

  FValidationDataLoader := TMultiDataLoader.Create([
    TImageDataLoader.Create(CValidationCatFolder, '*.jpg', [1, 0], 16),
    TImageDataLoader.Create(CValidationDogFolder, '*.jpg', [0, 1], 16)
  ]);
  if TFile.Exists(CAutoSave) then
    LoadFromFile(CAutoSave)
  else
    actNew.Execute;
end;

function TNedMain.CreateStorage: TNodeViewStorage;
begin
  Result := TNodeViewStorage.Create();
  Result.RegisterClass(TConvolutionNode, TConvolutionLayerData);
  Result.RegisterClass(TDenseNode, TDenseLayerData);
  Result.RegisterClass(TPoolingNode, TPoolingLayerData);
  Result.RegisterClass(TStartNode, TStartNodeData);
end;

procedure TNedMain.EndTraining;
begin
  FIsTraining := False;
  actTrain.Enabled := True;
  FLog.Add(lkMessage, 'Training finished');
end;

procedure TNedMain.FormClose(Sender: TObject; var Action: TCloseAction);
begin
  SaveToFile(CAutoSave);
end;

procedure TNedMain.LoadFromFile(const AFile: string);
var
  LProject: TNedProject;
  LStorage: TNodeViewStorage;
begin
  LProject := TNedProject.Create();
  LStorage := CreateStorage();
  try
    LProject.LoadFromFile(AFile);
    LStorage.LoadView(FView, LProject);
  finally
    LProject.Free;
    LStorage.Free;
  end;
end;

function TNedMain.RebuildNetwork: Boolean;
var
  LBuilder: TNetworkBuilder;
  LProject: TNedProject;
  LStorage: TNodeViewStorage;
begin
  if FIsTraining then
    Exit(False);
  FLog.Add(lkMessage, 'Building network');
  FNetwork.Free;
  LProject := TNedProject.Create();
  LStorage := CreateStorage();
  LBuilder := TNetworkBuilder.Create();
  try
    LStorage.SaveView(FView, LProject);
    LBuilder.Logger := FLog.Add;
    FNetwork := LBuilder.Execute(LProject, nil, TOptimizers.SGD(0.001));
    Result := Assigned(FNetwork);
    if Result then
      FLog.Add(lkMessage, 'Success')
    else
      FLog.Add(lkError, 'Failed');
  finally
    LBuilder.Free;
    LStorage.Free;
    LProject.Free;
  end;
end;

procedure TNedMain.SaveToFile(const AFile: string);
var
  LProject: TNedProject;
  LStorage: TNodeViewStorage;
begin
  LProject := TNedProject.Create();
  LStorage := CreateStorage();
  try
    LStorage.SaveView(FView, LProject);
    LProject.SaveToFile(AFile);
  finally
    LProject.Free;
    LStorage.Free;
  end;
end;

procedure TNedMain.TrainingProgress(const AEpoch: Integer; ALoss, ADataLoss, AAccuracy: Single);
begin
  FTrainingView.AddEpoch(AEpoch, ALoss, ADataLoss, AAccuracy);
end;

end.
