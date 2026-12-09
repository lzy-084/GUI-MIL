#!/usr/bin/env python3
"""Three-class image training, validation-only selection, binary patient testing."""
from __future__ import annotations
import argparse,csv,hashlib,json,random,statistics
from collections import Counter,defaultdict
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from PIL import Image

CLASSES={'gastritis':0,'ulcer':1,'normal':2}
EXTS={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}
def read_csv(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
 if not rows:raise ValueError('Empty CSV: '+str(path))
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def write_json(path,obj):
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def pixel_hash(path):
 # Same RGB decoding as the training dataset. No resizing before hashing.
 with Image.open(path) as im:
  im=im.convert('RGB');im.load()
  return hashlib.sha256(f'{im.width},{im.height}:'.encode()+im.tobytes()).hexdigest()
def three_metrics(y,pred):
 cm=np.zeros((3,3),dtype=int)
 for a,b in zip(y,pred):cm[int(a),int(b)]+=1
 if np.any(cm.sum(1)==0):raise ValueError('All three classes must be present in validation')
 return dict(balanced_accuracy=float(np.mean(np.diag(cm)/cm.sum(1))),accuracy=float(np.trace(cm)/cm.sum()),confusion_matrix=cm.tolist())
def binary_auc(y,scores):
 pairs=sorted(zip(scores,y));ranks=0.;i=0
 while i<len(pairs):
  j=i+1
  while j<len(pairs) and pairs[j][0]==pairs[i][0]:j+=1
  ranks+=sum(v[1] for v in pairs[i:j])*(i+1+j)/2;i=j
 pos=sum(y);neg=len(y)-pos
 return float((ranks-pos*(pos+1)/2)/(pos*neg)) if pos and neg else None
def patient_metrics(rows):
 tp=sum(int(r['label'])==1 and int(r['prediction'])==1 for r in rows)
 fn=sum(int(r['label'])==1 and int(r['prediction'])==0 for r in rows)
 tn=sum(int(r['label'])==0 and int(r['prediction'])==0 for r in rows)
 fp=sum(int(r['label'])==0 and int(r['prediction'])==1 for r in rows)
 if not tp+fn or not tn+fp:raise ValueError('Both patient classes required')
 recall=tp/(tp+fn);spec=tn/(tn+fp)
 return dict(num_patients=len(rows),TP=tp,FN=fn,FP=fp,TN=tn,balanced_accuracy=(recall+spec)/2,recall=recall,specificity=spec,
  precision=tp/(tp+fp) if tp+fp else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,accuracy=(tp+tn)/len(rows),
  roc_auc=binary_auc([int(r['label']) for r in rows],[float(r['gu_score']) for r in rows]))
def aggregate(rows):
 groups=defaultdict(list)
 for r in rows:groups[r['patient_id']].append(r)
 result=[]
 for pid,rr in sorted(groups.items()):
  labels={int(r['label']) for r in rr}
  if len(labels)!=1:raise ValueError('Inconsistent patient diagnosis: '+pid)
  result.append(dict(patient_id=pid,label=labels.pop(),num_images=len(rr),prediction=int(any(int(r['image_prediction'])==1 for r in rr)),
   gu_score=max(float(r['p_ulcer']) for r in rr),num_gu_images=sum(int(r['image_prediction'])==1 for r in rr)))
 return result

def prepare(a):
 out=a.output_root.resolve()
 if out.exists():raise FileExistsError('Use a new output directory: '+str(out))
 sources=[];seen={};seen_labels={};excluded=[]
 for name,folder in [('ulcer',a.ulcer_dir),('gastritis',a.gastritis_dir),('normal',a.normal_dir)]:
  folder=folder.expanduser().resolve()
  if not folder.is_dir():raise FileNotFoundError(folder)
  paths=[p for p in sorted(folder.rglob('*')) if p.is_file() and p.suffix.lower() in EXTS and not any(x.startswith('.') for x in p.relative_to(folder).parts)]
  if len(paths)<2:raise ValueError('At least 2 images required: '+name)
  for p in paths:
   digest=pixel_hash(p)
   if digest in seen:
    if seen_labels[digest]!=CLASSES[name]:raise ValueError('Conflicting image labels: '+str(p)+' and '+seen[digest])
    excluded.append(dict(class_name=name,image_path=str(p),reason='duplicate_within_source_class',matched_path=seen[digest],pixel_sha256=digest))
    continue
   seen[digest]=str(p);seen_labels[digest]=CLASSES[name]
   sources.append(dict(image_path=str(p),class_name=name,label=CLASSES[name],pixel_sha256=digest,file_sha256=sha(p)))
 raw_gu=sum(r['label']==1 for r in sources)+sum(r['class_name']=='ulcer' for r in excluded)
 if raw_gu!=a.expected_gu:raise ValueError(f'Unexpected input GU count: expected {a.expected_gu}, found {raw_gu}')
 source_counts=Counter(r['class_name'] for r in sources)
 real=read_csv(a.test_manifest);needed={'image_path','patient_id','label','split'}
 if not real or not needed<=set(real[0]):raise ValueError('Real manifest missing required columns')
 # A real patient may occur in only one split.
 patient_splits=defaultdict(set)
 for r in real:patient_splits[r['patient_id']].add(r['split'])
 if any(len(s)>1 for s in patient_splits.values()):raise ValueError('Real patient crosses splits')
 test=[r for r in real if r['split']=='test']
 if not test:raise ValueError('No test rows')
 normalized=[];test_seen=set();test_hash_paths={}
 for r in test:
  p=Path(r['image_path']).expanduser()
  if not p.is_absolute():p=a.test_manifest.resolve().parent/p
  p=p.resolve();digest=pixel_hash(p)
  test_hash_paths[digest]=str(p)
  if digest in test_seen:print('Repeated test pixels retained: '+str(p),flush=True)
  test_seen.add(digest);label=int(r['label'])
  if label not in (0,1):raise ValueError('Real test diagnosis must be 0/1')
  normalized.append(dict(image_path=str(p),patient_id=r['patient_id'],label=label,split='test',pixel_sha256=digest,file_sha256=sha(p)))
 aggregate([dict(r,image_prediction=0,p_ulcer=0.) for r in normalized])
 kept=[]
 for r in sources:
  if r['pixel_sha256'] in test_hash_paths:
   excluded.append(dict(class_name=r['class_name'],image_path=r['image_path'],reason='overlap_with_real_test',matched_path=test_hash_paths[r['pixel_sha256']],pixel_sha256=r['pixel_sha256']))
  else:kept.append(r)
 sources=kept
 for name,label in CLASSES.items():
  if sum(r['label']==label for r in sources)<2:raise ValueError('Fewer than 2 usable images remain: '+name)

 rng=random.Random(a.split_seed);split=[]
 for label in range(3):
  rr=[dict(r) for r in sources if r['label']==label];rng.shuffle(rr)
  nv=max(1,min(len(rr)-1,int(len(rr)*a.val_fraction+0.5)))
  for i,r in enumerate(rr):r['split']='val' if i<nv else 'train';split.append(r)
 out.mkdir(parents=True);write_csv(out/'image_split.csv',split);write_csv(out/'real_test.csv',normalized)
 counts=[dict(class_name=name,train=sum(r['label']==label and r['split']=='train' for r in split),val=sum(r['label']==label and r['split']=='val' for r in split)) for name,label in CLASSES.items()]
 write_csv(out/'split_counts.csv',counts)
 with (out/'excluded_source_images.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['class_name','image_path','reason','matched_path','pixel_sha256']);w.writeheader();w.writerows(excluded)
 removal_counts=[dict(class_name=name,within_source_removed=sum(r['class_name']==name and r['reason']=='duplicate_within_source_class' for r in excluded),test_overlap_removed=sum(r['class_name']==name and r['reason']=='overlap_with_real_test' for r in excluded),retained=sum(r['class_name']==name for r in sources)) for name in CLASSES]
 write_csv(out/'deduplication_counts.csv',removal_counts)
 print('Deduplication:',json.dumps(removal_counts,ensure_ascii=False),flush=True)
 write_json(out/'data_audit.json',dict(class_mapping=CLASSES,split_seed=a.split_seed,val_fraction=a.val_fraction,
  annotated_sampling_unit='Each image treated as a different patient, per supplied assumption; source patient identity not verified.',
  overlap_check='Same-class exact RGB duplicates and source/test exact RGB overlaps excluded from annotated sources; real test kept unchanged. Cross-class conflicts stop processing. Near duplicates and patient identity not established.',deduplication_counts=removal_counts,
  image_split_sha256=sha(out/'image_split.csv'),real_test_sha256=sha(out/'real_test.csv'),real_manifest_sha256=sha(a.test_manifest),
  real_test_images=len(normalized),real_test_patients=len({r['patient_id'] for r in normalized}),counts=counts,
  source_note='GU source is the previously model-selected 70-image subset; training conclusions are conditional on this source collection.'))
 print(json.dumps(counts,ensure_ascii=False),flush=True)

def verify(root,which):
 audit=json.loads((root/'data_audit.json').read_text());name='image_split.csv' if which=='images' else 'real_test.csv'
 if sha(root/name)!=audit['image_split_sha256' if which=='images' else 'real_test_sha256']:raise ValueError('Manifest changed')
 rows=read_csv(root/name)
 for r in rows:
  if sha(r['image_path'])!=r['file_sha256']:raise ValueError('Image changed: '+r['image_path'])
 return rows

def setup_torch():
 global torch,transforms,models,DataLoader,WeightedRandomSampler
 import torch
 from torchvision import transforms,models
 from torch.utils.data import DataLoader,WeightedRandomSampler

def set_seed(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def make_model(name,pretrained):
 if name=='resnet50':
  m=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None);m.fc=torch.nn.Linear(m.fc.in_features,3)
 elif name=='densenet121':
  m=models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None);m.classifier=torch.nn.Linear(m.classifier.in_features,3)
 elif name=='convnext_tiny':
  m=models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None);m.classifier[2]=torch.nn.Linear(m.classifier[2].in_features,3)
 else:raise ValueError(name)
 return m

def transform(size,train):
 steps=[transforms.Resize((size,size),interpolation=transforms.InterpolationMode.BICUBIC)]
 if train:steps += [transforms.RandomHorizontalFlip(),transforms.RandomRotation(10)]
 return transforms.Compose(steps+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

class Images:
 def __init__(self,rows,tf):self.rows=rows;self.tf=tf
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  with Image.open(self.rows[i]['image_path']) as im:x=self.tf(im.convert('RGB'))
  return x,int(self.rows[i]['label']),i

def context(device,amp):return torch.autocast('cuda',dtype=torch.float16) if amp and device.type=='cuda' else nullcontext()

def predict(model,loader,device,amp):
 model.eval();probs=[];labels=[];indices=[];loss_sum=0
 with torch.inference_mode():
  for x,y,i in loader:
   x=x.to(device);yy=y.to(device)
   with context(device,amp):logits=model(x);loss=torch.nn.functional.cross_entropy(logits,yy)
   if not torch.isfinite(logits).all():raise ValueError('Nonfinite model outputs')
   probs.append(logits.float().softmax(1).cpu().numpy());labels.extend(y.tolist());indices.extend(i.tolist());loss_sum+=float(loss)*len(y)
 order=np.argsort(indices)
 if sorted(indices)!=list(range(len(loader.dataset))):raise ValueError('Prediction row mismatch')
 return np.concatenate(probs)[order],np.array(labels)[order],loss_sum/len(labels)

def train(a):
 setup_torch();root=a.work_root.resolve();rows=verify(root,'images')
 folder=root/'training'
 if folder.exists():raise FileExistsError('Training outputs already exist')
 device=torch.device(a.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 train_rows=[r for r in rows if r['split']=='train'];val_rows=[r for r in rows if r['split']=='val']
 counts=np.bincount([int(r['label']) for r in train_rows],minlength=3)
 if min(counts)==0:raise ValueError('Missing train class')
 folder.mkdir();summaries=[]
 for architecture in a.architectures:
  for balance in a.balances:
   for seed in a.seeds:
    set_seed(seed);run=folder/f'{architecture}_{balance}_seed{seed}';run.mkdir()
    model=make_model(architecture,not a.no_pretrained).to(device)
    dataset=Images(train_rows,transform(a.image_size,True));valset=Images(val_rows,transform(a.image_size,False))
    gen=torch.Generator().manual_seed(seed)
    sampler=WeightedRandomSampler(torch.tensor([1/counts[int(r['label'])] for r in train_rows],dtype=torch.double),len(dataset),replacement=True,generator=gen) if balance=='sampler' else None
    loader=DataLoader(dataset,batch_size=a.batch_size,shuffle=sampler is None,sampler=sampler,num_workers=a.workers,pin_memory=device.type=='cuda',generator=gen)
    validation=DataLoader(valset,batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=device.type=='cuda')
    weights=torch.tensor(len(dataset)/(3*counts),dtype=torch.float32,device=device) if balance=='weighted_ce' else None
    criterion=torch.nn.CrossEntropyLoss(weight=weights)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs)
    scaler=torch.cuda.amp.GradScaler(enabled=a.amp and device.type=='cuda')
    best=(-1.,float('-inf'));bad=0;history=[];best_epoch=0
    for epoch in range(1,a.epochs+1):
     model.train();total=0.;n=0
     for x,y,_ in loader:
      x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
      with context(device,a.amp):loss=criterion(model(x),y)
      if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
      scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();total+=float(loss.detach())*len(y);n+=len(y)
     scheduler.step();prob,y,vloss=predict(model,validation,device,a.amp);metric=three_metrics(y,prob.argmax(1));score=(metric['balanced_accuracy'],-vloss)
     history.append(dict(epoch=epoch,train_loss=total/n,val_loss=vloss,val_bacc=metric['balanced_accuracy']))
     write_csv(run/'history.csv',history)
     if score>best:
      best=score;bad=0;best_epoch=epoch
      torch.save(dict(model=model.state_dict(),architecture=architecture,image_size=a.image_size,class_mapping=CLASSES,balance=balance,seed=seed,epoch=epoch,
       val_metrics=metric,val_loss=vloss,image_split_sha256=sha(root/'image_split.csv'),real_test_sha256=sha(root/'real_test.csv'),config=vars(a)|{'work_root':str(root)}),run/'best.pt')
      write_csv(run/'validation_predictions.csv',[dict(image_path=r['image_path'],label=r['label'],prediction=int(p.argmax()),p_gastritis=float(p[0]),p_ulcer=float(p[1]),p_normal=float(p[2])) for r,p in zip(val_rows,prob)])
     else:bad+=1
     print(f'{run.name} epoch={epoch} val_bacc={metric["balanced_accuracy"]:.4f} val_loss={vloss:.4f}',flush=True)
     if bad>=a.patience:break
    summaries.append(dict(architecture=architecture,balance=balance,seed=seed,best_epoch=best_epoch,val_bacc=best[0],val_loss=-best[1],checkpoint=str(run/'best.pt')))
    write_csv(folder/'validation_model_comparison.csv',summaries)
    del model,optimizer,scheduler,scaler,loader,validation
    if device.type=='cuda':torch.cuda.empty_cache()
 # Deterministic tie break: higher validation BAcc, lower unweighted loss, then run order.
 best_run=max(summaries,key=lambda r:(r['val_bacc'],-r['val_loss']))
 write_json(root/'selected_model.json',dict(**best_run,selection='Validation three-class BAcc; ties resolved by lower unweighted validation CE. No test performance used.',checkpoint_sha256=sha(best_run['checkpoint'])))
 print('Selected:',json.dumps(best_run),flush=True)

def evaluate(a):
 setup_torch();root=a.work_root.resolve();rows=verify(root,'test');out=root/'real_patient_test'
 if out.exists():raise FileExistsError('Test outputs already exist')
 chosen=json.loads((root/'selected_model.json').read_text());checkpoint=Path(chosen['checkpoint'])
 if sha(checkpoint)!=chosen['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
 try:ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
 except TypeError:ck=torch.load(checkpoint,map_location='cpu')
 if ck['class_mapping']!=CLASSES or ck['real_test_sha256']!=sha(root/'real_test.csv') or ck['image_split_sha256']!=sha(root/'image_split.csv'):raise ValueError('Checkpoint/data mismatch')
 device=torch.device(a.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 model=make_model(ck['architecture'],False);model.load_state_dict(ck['model'],strict=True);model=model.to(device)
 loader=DataLoader(Images(rows,transform(ck['image_size'],False)),batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=device.type=='cuda')
 prob,_,_=predict(model,loader,device,a.amp)
 images=[dict(r,image_prediction=int(p.argmax()),p_gastritis=float(p[0]),p_ulcer=float(p[1]),p_normal=float(p[2])) for r,p in zip(rows,prob)]
 patients=aggregate(images);metric=patient_metrics(patients);out.mkdir()
 write_csv(out/'image_predictions.csv',images);write_csv(out/'patient_predictions.csv',patients);write_json(out/'metrics.json',metric)
 write_csv(out/'metrics.csv',[metric])
 write_json(out/'evaluation_settings.json',dict(selected_model=chosen,rule='Patient GU iff any image three-class argmax is ulcer (class 1).',auc_score='Maximum image ulcer softmax probability per patient.',amp=a.amp,num_images=len(images),test_labels='Patient diagnoses, not per-image truth; image-level test accuracy is not reported.'))
 print(json.dumps(metric,indent=2),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('prepare');q.add_argument('--ulcer-dir',type=Path,required=True);q.add_argument('--gastritis-dir',type=Path,required=True);q.add_argument('--normal-dir',type=Path,required=True);q.add_argument('--test-manifest',type=Path,required=True);q.add_argument('--output-root',type=Path,required=True);q.add_argument('--expected-gu',type=int,default=70);q.add_argument('--split-seed',type=int,default=2026);q.add_argument('--val-fraction',type=float,default=.2)
 q=sub.add_parser('train');q.add_argument('--work-root',type=Path,required=True);q.add_argument('--architectures',nargs='+',choices=['resnet50','densenet121','convnext_tiny'],default=['resnet50','densenet121','convnext_tiny']);q.add_argument('--balances',nargs='+',choices=['weighted_ce','sampler'],default=['weighted_ce','sampler']);q.add_argument('--seeds',type=int,nargs='+',default=[2026]);q.add_argument('--epochs',type=int,default=100);q.add_argument('--patience',type=int,default=20);q.add_argument('--image-size',type=int,default=224);q.add_argument('--lr',type=float,default=1e-4);q.add_argument('--weight-decay',type=float,default=1e-4);q.add_argument('--no-pretrained',action='store_true')
 for name in ['train','evaluate']:
  q=sub.choices['train'] if name=='train' else sub.add_parser('evaluate')
  if name=='evaluate':q.add_argument('--work-root',type=Path,required=True)
  q.add_argument('--device',default='cuda:0');q.add_argument('--batch-size',type=int,default=32);q.add_argument('--workers',type=int,default=4);q.add_argument('--amp',action='store_true')
 a=p.parse_args()
 if a.command=='prepare':
  if not 0<a.val_fraction<1:p.error('val-fraction must be between 0 and 1')
  prepare(a)
 elif a.command=='train':
  if min(a.epochs,a.patience,a.batch_size)<1 or len(a.seeds)!=len(set(a.seeds)):p.error('Invalid training settings')
  train(a)
 else:evaluate(a)
if __name__=='__main__':main()
