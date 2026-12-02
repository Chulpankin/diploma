"""Collect saved classification results for the diploma without retraining."""
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from classification_core import MODEL_NAMES

root=Path('results/classification'); rows=[]
for n in (23,16):
    for model in MODEL_NAMES:
        slug=model.lower().replace('-','_');folder=root/f'{n}_classes'/slug
        metrics=folder/'test_metrics.json'
        if not metrics.exists():continue
        d=json.loads(metrics.read_text(encoding='utf-8'))
        rows.append({'classes':n,'model':model,'accuracy':d['test']['accuracy'],'macro_f1':d['test']['macro_f1'],'weighted_f1':d['test']['weighted_f1'],'test_loss':d['test']['loss'],'best_epoch':d['best_epoch']})
        hist=folder/'history.csv'
        if hist.exists():
            df=pd.read_csv(hist)
            plt.figure(figsize=(8,5))
            plt.plot(df.epoch,df.train_macro_f1,label='Train Macro F1')
            plt.plot(df.epoch,df.val_macro_f1,label='Validation Macro F1')
            plt.xlabel('Epoch');plt.ylabel('Macro F1');plt.title(f'{model} - {n} classes');plt.legend();plt.grid(alpha=.3);plt.tight_layout();plt.savefig(folder/'learning_curve.png',dpi=180);plt.close()
if not rows:raise SystemExit('No test_metrics.json found. Train/evaluate models first.')
out=root/'comparison.csv';pd.DataFrame(rows).sort_values(['classes','macro_f1'],ascending=[False,False]).to_csv(out,index=False,encoding='utf-8-sig')
print(pd.DataFrame(rows).to_string(index=False));print('Saved:',out)
