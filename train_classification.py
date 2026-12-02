"""Resume-safe training and test evaluation for Hyper-Kvasir 23/16 classes.
Example: python train_classification.py --classes 16 --model EfficientNet-B0 --epochs 10
"""
import argparse,csv,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from classification_core import build_data,build_model,MODEL_NAMES,set_seed,SEED


def atomic_save(obj,path):
    temp=path.with_name(path.name+'.tmp')
    torch.save(obj,temp);os.replace(temp,path)

def compute(model, loader, loss_fn, device, optimizer=None, collect=False):
    is_train=optimizer is not None
    model.train(is_train)
    losses=0.;targets=[];preds=[]
    for images,labels in loader:
        images,labels=images.to(device),labels.to(device)
        with torch.set_grad_enabled(is_train):
            logits=model(images);loss=loss_fn(logits,labels)
            if is_train:
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        losses+=float(loss.item())*len(labels)
        targets.extend(labels.detach().cpu().tolist())
        preds.extend(logits.argmax(1).detach().cpu().tolist())
    scores={'loss':losses/len(loader.dataset),'accuracy':accuracy_score(targets,preds),'macro_f1':f1_score(targets,preds,average='macro',zero_division=0),'weighted_f1':f1_score(targets,preds,average='weighted',zero_division=0)}
    if collect:scores.update(targets=targets,predictions=preds)
    return scores

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data/classification')
    ap.add_argument('--classes',type=int,choices=[16,23],default=16)
    ap.add_argument('--model',choices=MODEL_NAMES,default='EfficientNet-B0')
    ap.add_argument('--epochs',type=int,default=10,help='Total number of epochs, not additional')
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--evaluate-only',action='store_true')
    ap.add_argument('--no-pretrained',action='store_true',help='Only for fresh training; differs from original experiment')
    args=ap.parse_args()
    set_seed()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    slug=args.model.lower().replace('-','_')
    out=Path('results/classification')/f'{args.classes}_classes'/slug
    ckpt_dir=Path('checkpoints/classification')/f'{args.classes}_classes'/slug
    out.mkdir(parents=True,exist_ok=True);ckpt_dir.mkdir(parents=True,exist_ok=True)
    best_path=ckpt_dir/'best.pth';last_path=ckpt_dir/'last.pth'
    loaders,names,weights,sizes=build_data(args.data,args.classes,args.batch_size,args.workers)
    (out/'classes.json').write_text(json.dumps(names,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Device:',device,'| splits:',sizes,'| model:',args.model,'| classes:',len(names),flush=True)
    # Initialize architecture without internet when loading checkpoints.
    has_resume=last_path.exists() and not args.evaluate_only
    model=build_model(args.model,len(names),pretrained=not(args.evaluate_only or has_resume or args.no_pretrained)).to(device)
    criterion=nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2)
    start=1;best_f1=-1.;best_epoch=0
    if has_resume:
        state=torch.load(last_path,map_location='cpu',weights_only=True)
        if state['model_name']!=args.model or state['classes']!=names:raise ValueError('Checkpoint metadata mismatch')
        model.load_state_dict(state['model_state_dict']);optimizer.load_state_dict(state['optimizer_state_dict']);scheduler.load_state_dict(state['scheduler_state_dict'])
        start=state['epoch']+1;best_f1=state['best_f1'];best_epoch=state['best_epoch']
        print(f'Resuming at epoch {start}; best Val Macro F1 {best_f1:.4f}',flush=True)
    if not args.evaluate_only:
        for epoch in range(start,args.epochs+1):
            train=compute(model,loaders['train'],criterion,device,optimizer)
            val=compute(model,loaders['validation'],criterion,device)
            scheduler.step(val['macro_f1'])
            if val['macro_f1']>best_f1:
                best_f1=val['macro_f1'];best_epoch=epoch
                atomic_save({'model_state_dict':model.state_dict(),'epoch':epoch,'best_val_macro_f1':best_f1,'classes':names,'model_name':args.model,'image_size':224},best_path)
            row={'epoch':epoch,'lr':optimizer.param_groups[0]['lr'],**{'train_'+k:v for k,v in train.items()},**{'val_'+k:v for k,v in val.items()}}
            hist=out/'history.csv'
            # append only completed epochs; no need to retain in memory.
            with hist.open('a',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(row));
                if f.tell()==0:w.writeheader()
                w.writerow(row)
            atomic_save({'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict(),'epoch':epoch,'best_f1':best_f1,'best_epoch':best_epoch,'classes':names,'model_name':args.model},last_path)
            print(f"Epoch {epoch:02d}/{args.epochs}: train F1 {train['macro_f1']:.4f}; val F1 {val['macro_f1']:.4f}; val Acc {val['accuracy']:.4f} | saved",flush=True)
    if not best_path.exists():raise FileNotFoundError(f'No best checkpoint: {best_path}')
    best=torch.load(best_path,map_location='cpu',weights_only=True)
    if best['classes']!=names or best['model_name']!=args.model:raise ValueError('Best checkpoint metadata mismatch')
    model.load_state_dict(best['model_state_dict'])
    test=compute(model,loaders['test'],criterion,device,collect=True)
    targets=test.pop('targets');predictions=test.pop('predictions')
    pd.DataFrame(classification_report(targets,predictions,labels=list(range(len(names))),target_names=names,output_dict=True,zero_division=0)).T.to_csv(out/'classification_report.csv',encoding='utf-8-sig')
    pd.DataFrame(confusion_matrix(targets,predictions,labels=range(len(names))),index=names,columns=names).to_csv(out/'confusion_matrix.csv',encoding='utf-8-sig')
    pd.DataFrame({'target':targets,'prediction':predictions}).to_csv(out/'test_predictions.csv',index=False)
    summary={'model':args.model,'classes':len(names),'best_epoch':best['epoch'],'validation_best_macro_f1':best['best_val_macro_f1'],'split_sizes':sizes,'test':test}
    (out/'test_metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Test:',test,'| best epoch:',best['epoch']);print('Saved results:',out.resolve())

if __name__=='__main__':main()
