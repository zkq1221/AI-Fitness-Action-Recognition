"""Train the exact professor MLP architecture with three output classes."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import TensorDataset, DataLoader
from utils.core import ROOT, LABELS, baseline_class, sha256, load_npz


def metrics(labels, probabilities, ids, folder, prefix):
    """Video-level average probabilities avoid long videos dominating evaluation."""
    video_ids=np.unique(ids)
    truth=[]; predicted=[]; records=[]
    for video_id in video_ids:
        selected=ids==video_id
        actual=np.unique(labels[selected])
        if len(actual)!=1:
            raise ValueError('Inconsistent labels for a video')
        scores=probabilities[selected].mean(axis=0)
        prediction=int(scores.argmax()); target=int(actual[0])
        truth.append(target); predicted.append(prediction)
        records.append({'video_id':str(video_id),'true':target,'predicted':prediction,
                        'confidence':float(scores[prediction]),'correct':prediction==target})
    report=classification_report(truth,predicted,labels=[0,1,2],target_names=list(LABELS),output_dict=True,zero_division=0)
    report['accuracy']=float(np.mean(np.asarray(truth)==predicted))
    report['confusion_matrix']=confusion_matrix(truth,predicted,labels=[0,1,2]).tolist()
    (folder/f'{prefix}_metrics.json').write_text(json.dumps(report,indent=2))
    (folder/f'{prefix}_predictions.json').write_text(json.dumps(records,indent=2))
    figure,axis=plt.subplots(figsize=(7,6))
    ConfusionMatrixDisplay(np.array(report['confusion_matrix']),display_labels=list(LABELS)).plot(ax=axis,colorbar=False)
    axis.set_title(f'{prefix}: video-level accuracy {report["accuracy"]:.3f}')
    figure.tight_layout(); figure.savefig(folder/f'{prefix}_confusion_matrix.png',dpi=200); plt.close(figure)
    return report


def train(dataset, output, epochs=30, diagnosis='Initial professor baseline', change='num_classes=3'):
    if (ROOT/'results/final_model.json').exists():
        raise ValueError('Final model frozen: do not tune after viewing independent tests')
    if output.exists() or epochs<1:
        raise ValueError('Use a new run directory and positive epoch count')
    payload=load_npz(dataset)
    config=json.loads(dataset.with_suffix('.json').read_text())
    if config.get('labels') != LABELS:
        raise ValueError('Dataset label mapping is missing or outdated; rebuild using current classes')
    for split in ['train','val']:
        if set(payload['y_'+split].tolist())!={0,1,2}:
            raise ValueError('All three classes required')
        if not np.isfinite(payload['X_'+split]).all():
            raise ValueError('Nonfinite inputs')
    if set(payload['ids_train']) & set(payload['ids_val']):
        raise ValueError('Video leakage')
    torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model=baseline_class()(input_size=config['length']*config.get('feature_dim',99),num_classes=3)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    class_weights = None
    if config.get('class_balanced_loss', False):
        counts = np.bincount(payload['y_train'], minlength=3)
        class_weights = torch.tensor(counts.sum()/(3*counts), dtype=torch.float32)
    loss_function=torch.nn.CrossEntropyLoss(weight=class_weights)
    train_x=torch.from_numpy(payload['X_train']); train_y=torch.from_numpy(payload['y_train'])
    val_x=torch.from_numpy(payload['X_val']); val_y=torch.from_numpy(payload['y_val'])
    loader=DataLoader(TensorDataset(train_x,train_y),batch_size=16,shuffle=True)
    output.mkdir(parents=True)
    best=-1; history=[]
    for epoch in range(epochs):
        model.train(); total_loss=0; correct=0
        for features,targets in loader:
            optimizer.zero_grad(); logits=model(features); loss=loss_function(logits,targets)
            loss.backward(); optimizer.step()
            total_loss+=float(loss.detach())*len(targets); correct+=int((logits.argmax(1)==targets).sum())
        model.eval()
        with torch.no_grad():
            logits=model(val_x); val_loss=float(loss_function(logits,val_y))
            probs=logits.softmax(1).numpy()
        predictions=[]; truths=[]
        for video in np.unique(payload['ids_val']):
            mask=payload['ids_val']==video
            predictions.append(int(probs[mask].mean(axis=0).argmax())); truths.append(int(payload['y_val'][mask][0]))
        accuracy=float(np.mean(np.asarray(predictions)==truths))
        history.append({'epoch':epoch+1,'train_loss':total_loss/len(train_y),'val_loss':val_loss,
            'train_window_accuracy':correct/len(train_y),'val_video_accuracy':accuracy})
        if accuracy>best:
            best=accuracy
            torch.save({'state_dict':model.state_dict(),'mean':torch.from_numpy(payload['mean']),
                'scale':torch.from_numpy(payload['scale']),'config':config,'labels':LABELS,
                'train_ids':payload['ids_train'].tolist(),'val_ids':payload['ids_val'].tolist(),
                'dataset_sha256':sha256(dataset),'epoch':epoch+1},output/'best_mlp.pth')
    checkpoint=torch.load(output/'best_mlp.pth',weights_only=True)
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    with torch.no_grad():
        probabilities=model(val_x).softmax(1).numpy()
    report=metrics(payload['y_val'],probabilities,payload['ids_val'],output,'validation')
    (output/'history.json').write_text(json.dumps(history,indent=2))
    (output/'experiment.json').write_text(json.dumps({'diagnosis':diagnosis,'change':change,
        'result':report,'interpretation_next':'PENDING: inspect real predictions and curves before choosing next change',
        'settings':{'epochs':epochs,'batch_size':16,'learning_rate':.001,'seed':42,'optimizer':'Adam',
                    'device':'cpu','selection':'video-level validation accuracy; earliest tie'},
        'baseline_source_sha256':sha256(ROOT/('reference/p3_train_mlp.py' if (ROOT/'reference/p3_train_mlp.py').exists() else 'utils/models.py'))},indent=2))
    figure,axes=plt.subplots(1,2,figsize=(11,4))
    for field in ['train_loss','val_loss']:
        axes[0].plot([row[field] for row in history],label=field)
    for field in ['train_window_accuracy','val_video_accuracy']:
        axes[1].plot([row[field] for row in history],label=field)
    for axis in axes: axis.set_xlabel('Epoch index'); axis.legend()
    figure.tight_layout(); figure.savefig(output/'training_curves.png',dpi=200); plt.close(figure)
    print(json.dumps({'validation_video_accuracy':report['accuracy'],'checkpoint':str(output/'best_mlp.pth')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--diagnosis',default='Initial professor baseline')
    parser.add_argument('--change',default='num_classes=3; shared preprocessing')
    args=parser.parse_args(); train(args.dataset,args.output,args.epochs,args.diagnosis,args.change)
