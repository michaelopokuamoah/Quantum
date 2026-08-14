import base64, io, json, random
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'cnn_tiles_dataset.csv'
MANIFEST=ROOT/'training_annotations'/'manifest.jsonl'

def base_rows():
    rows=[]
    if BASE.exists():
        df=pd.read_csv(BASE)
        for _,r in df.iterrows():
            if r.get('label') in ('mining','not_mining') and isinstance(r.get('tile_image'),str) and r.tile_image.startswith('data:image/'):
                rows.append({'label':r.label,'data_url':r.tile_image,'source':'baseline'})
    return rows

def new_rows():
    rows=[]
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            try:
                r=json.loads(line);p=Path(r['image'])
                if r['label'] in ('mining','not_mining') and p.exists(): rows.append({'label':r['label'],'path':str(p),'source':'verified_annotation'})
            except Exception: pass
    return rows

rows=base_rows()+new_rows()
if len(rows)<40: raise SystemExit('Not enough verified images to retrain safely')
y=np.array([1 if r['label']=='mining' else 0 for r in rows],dtype=np.int64)
idx=np.arange(len(rows));tr,te=train_test_split(idx,test_size=.20,random_state=SEED,stratify=y);tr,va=train_test_split(tr,test_size=.15,random_state=SEED,stratify=y[tr])

class DS(Dataset):
    def __init__(self,ids,augment=False):self.ids=np.array(ids);self.augment=augment
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        r=rows[self.ids[i]]
        if 'data_url' in r:b=base64.b64decode(r['data_url'].split(',',1)[1]);im=Image.open(io.BytesIO(b))
        else:im=Image.open(r['path'])
        im=im.convert('RGB').resize((64,64));x=np.asarray(im,dtype=np.float32)/255.0
        if self.augment and random.random()<.5:x=x[:,::-1].copy()
        return torch.from_numpy(x.transpose(2,0,1)),torch.tensor(float(r['label']=='mining'),dtype=torch.float32)
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1)));self.fc=nn.Linear(32,1)
    def forward(self,x):return self.fc(self.features(x).flatten(1)).squeeze(1)

def evalm(model,dl):
    model.eval();ys=[];ps=[]
    with torch.no_grad():
        for x,t in dl:ps+=torch.sigmoid(model(x)).numpy().tolist();ys+=t.numpy().tolist()
    ys=np.array(ys,dtype=int);ps=np.array(ps);pr=(ps>=.5).astype(int);auc=roc_auc_score(ys,ps) if len(np.unique(ys))>1 else .5
    return ys,ps,pr,auc

model=SmallCNN();pos=(y[tr]==0).sum()/max(1,(y[tr]==1).sum());loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos)));opt=torch.optim.Adam(model.parameters(),lr=8e-4,weight_decay=1e-4)
train=DataLoader(DS(tr,True),32,shuffle=True);val=DataLoader(DS(va),64);test=DataLoader(DS(te),64)
best=None;best_auc=-1
for epoch in range(10):
    model.train()
    for x,t in train:opt.zero_grad();loss=loss_fn(model(x),t);loss.backward();opt.step()
    _,_,_,auc=evalm(model,val)
    if auc>best_auc:best_auc=auc;best={k:v.detach().clone() for k,v in model.state_dict().items()}
model.load_state_dict(best);ty,tp,pr,auc=evalm(model,test)
metrics={'model':'CNN Tile Classifier','dataset_total':len(rows),'verified_new_annotations':len(new_rows()),'accuracy_pct':round(accuracy_score(ty,pr)*100,1),'precision_pct':round(precision_score(ty,pr,zero_division=0)*100,1),'recall_pct':round(recall_score(ty,pr,zero_division=0)*100,1),'f1_pct':round(f1_score(ty,pr,zero_division=0)*100,1),'roc_auc':round(float(auc),3),'confusion_matrix':confusion_matrix(ty,pr).tolist(),'input':'64x64 RGB tile images','note':'Automatically retrained from baseline tiles plus new human-verified annotations.'}
old={}
try:old=json.loads((ROOT/'cnn_benchmark_metrics.json').read_text())
except Exception:pass
# Promotion policy: do not replace current model when both F1 and AUC are worse.
promote=(metrics['f1_pct']>=float(old.get('f1_pct',0)) or metrics['roc_auc']>=float(old.get('roc_auc',0)))
result={'promoted':promote,'candidate_metrics':metrics,'previous_metrics':old}
if promote:
    state={k:v.detach().cpu().tolist() for k,v in model.state_dict().items()}
    (ROOT/'qgif_image_cnn.json').write_text(json.dumps({'metrics':metrics,'weights':state}))
    torch.save({'state_dict':model.state_dict(),'metrics':metrics},ROOT/'qgif_image_cnn.pt')
    (ROOT/'cnn_benchmark_metrics.json').write_text(json.dumps(metrics,indent=2))
(ROOT/'incremental_training_result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
