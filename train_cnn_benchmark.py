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
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
ROOT=Path(__file__).resolve().parent
CSV=ROOT/'cnn_tiles_dataset.csv'

df=pd.read_csv(CSV)
df=df[df['label'].isin(['mining','not_mining']) & df['tile_image'].notna()].reset_index(drop=True)
y=(df.label=='mining').astype(np.int64).values
idx=np.arange(len(df))
tr,te=train_test_split(idx,test_size=.20,random_state=SEED,stratify=y)
# split train further for model selection, preserving test untouched
tr,va=train_test_split(tr,test_size=.15,random_state=SEED,stratify=y[tr])

class TileDS(Dataset):
    def __init__(self, ids, augment=False): self.ids=np.array(ids); self.augment=augment
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        r=df.iloc[self.ids[i]]
        b=base64.b64decode(r.tile_image.split(',',1)[1])
        im=Image.open(io.BytesIO(b)).convert('RGB').resize((64,64))
        x=np.asarray(im,dtype=np.float32)/255.0
        if self.augment and random.random()<.5: x=x[:,::-1].copy()
        x=torch.from_numpy(x.transpose(2,0,1))
        return x, torch.tensor(float(r.label=='mining'),dtype=torch.float32)

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1)),
        )
        self.fc=nn.Linear(32,1)
    def forward(self,x): return self.fc(self.features(x).flatten(1)).squeeze(1)

train_dl=DataLoader(TileDS(tr,True),batch_size=32,shuffle=True)
val_dl=DataLoader(TileDS(va),batch_size=64)
test_dl=DataLoader(TileDS(te),batch_size=64)
model=SmallCNN()
pos=(y[tr]==0).sum()/max(1,(y[tr]==1).sum())
loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos)))
opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)

best=None; best_auc=-1; history=[]
def evaluate(dl):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,t in dl:
            p=torch.sigmoid(model(x)).numpy(); ps.extend(p.tolist()); ys.extend(t.numpy().tolist())
    ys=np.asarray(ys,dtype=int); ps=np.asarray(ps); pred=(ps>=.5).astype(int)
    auc=roc_auc_score(ys,ps) if len(np.unique(ys))>1 else 0.5
    return ys,ps,pred,auc

for epoch in range(1,9):
    model.train(); total=0
    for x,t in train_dl:
        opt.zero_grad(); z=model(x); loss=loss_fn(z,t); loss.backward(); opt.step(); total+=loss.item()*len(x)
    vy,vp,vpred,vauc=evaluate(val_dl)
    history.append({'epoch':epoch,'loss':total/len(tr),'val_auc':float(vauc),'val_acc':float(accuracy_score(vy,vpred))})
    print(history[-1])
    if vauc>best_auc:
        best_auc=vauc; best={k:v.detach().clone() for k,v in model.state_dict().items()}
model.load_state_dict(best)
ty,tp,tpr,tauc=evaluate(test_dl)
metrics={
 'model':'Experimental Image CNN',
 'role':'offline image-tile benchmark; not part of the four-method live spectral consensus',
 'dataset_total':int(len(df)),'train_samples':int(len(tr)),'validation_samples':int(len(va)),'test_samples':int(len(te)),
 'accuracy_pct':round(accuracy_score(ty,tpr)*100,1),
 'precision_pct':round(precision_score(ty,tpr,zero_division=0)*100,1),
 'recall_pct':round(recall_score(ty,tpr,zero_division=0)*100,1),
 'f1_pct':round(f1_score(ty,tpr,zero_division=0)*100,1),
 'roc_auc':round(float(tauc),3),
 'confusion_matrix':confusion_matrix(ty,tpr).tolist(),
 'input':'64x64 RGB satellite tile images',
 'architecture':'Conv(3→8) + MaxPool + Conv(8→16) + MaxPool + Conv(16→32) + GlobalAvgPool + Dense',
 'split':'80/20 stratified holdout; 15% of training partition used for validation',
 'seed':SEED,
 'note':'Experimental benchmark. Live CNN inference is not enabled in the web API yet; live supervisor comparison remains GEE baseline + Random Forest + XGBoost + MLP.'
}
(ROOT/'cnn_benchmark_metrics.json').write_text(json.dumps(metrics,indent=2))
torch.save({'state_dict':model.state_dict(),'metrics':metrics},ROOT/'qgif_image_cnn.pt')
print(json.dumps(metrics,indent=2))
