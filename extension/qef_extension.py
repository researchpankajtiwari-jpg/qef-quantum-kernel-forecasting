from pathlib import Path
import sys,io,zipfile,re,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from sklearn.model_selection import TimeSeriesSplit
import time
C=Path(__file__).resolve().parent; O=C/'output';O.mkdir(exist_ok=True)
SOURCES={'ff_daily.zip':'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip','ff_monthly.zip':'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip','shiller.xls':'https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/0d0587e6-7cac-4f90-aca1-314aab25f4ae/ie_data.xls?ver=1796408277969'}
src=(C/'model_reference.py').read_text()
exec(src[:src.index('P=pathlib.Path(sys.argv[1])')])
exec(src[src.index('def zstates'):src.index('orig_out=')])
exec(src[src.index('grid='):src.index('pred_rows=[]')])
V=['Mkt-RF','SMB','HML','RMW','CMA','RF']
def source_factors(key):
 with zipfile.ZipFile(C/key) as f: txt=f.read(f.namelist()[0]).decode('latin1')
 n=8 if key=='ff_daily.zip' else 6
 rows=[line for line in txt.splitlines() if re.match(r'^\s*\d{'+str(n)+r'},',line)]
 arr=pd.read_csv(io.StringIO('\n'.join(rows)),header=None,names=['date']+V,dtype={'date':str})
 assert not (arr[V].abs()>=99).any().any() and arr.date.is_unique
 arr.index=pd.PeriodIndex(pd.to_datetime(arr.date,format='%Y%m%d' if n==8 else '%Y%m'),freq='M')
 if n==8: return ((1+arr[V]/100).groupby(level=0).prod()-1)*100
 return arr[V]
def load_shiller():
 z=pd.read_excel(C/'shiller.xls',sheet_name='Data',header=None).iloc[8:,[0,6,12]].copy()
 z.columns=['date','Rate','CAPE'];z=z.apply(pd.to_numeric,errors='coerce').dropna()
 yr=z.date.astype(int); month=np.rint((z.date-yr)*100).astype(int)
 z.index=pd.PeriodIndex.from_fields(year=yr,month=month,freq='M');assert z.index.is_unique
 return z[['Rate','CAPE']]
def scenario(p):
 global y
 name,key,clag=p; f=source_factors(key)
 d=f.join(load_shiller(),how='inner').sort_index()
 assert np.all(np.diff(d.index.asi8)==1)
 features=['CAPE','Rate','SMB','HML','RMW','CMA','Mkt-RF']
 d2=d.assign(target=d['Mkt-RF'].shift(-1))
 for col in features: d2[col]=d[col].shift(clag if col=='CAPE' else 1)
 d2=d2.dropna(subset=features+['target']);ix=d2.index; y=(d2.target>0).to_numpy().astype(int); x=d2[features].to_numpy()
 start=np.where(ix>=pd.Period('2017-09',freq='M'))[0][0]
 pp=[];tt=[];ss=[]; diagnostics=[]
 for left in range(start,len(y),24):
  tr=np.arange(left-1);te=np.arange(left,min(left+24,len(y)))
  assert ix[tr[-1]]+1<ix[te[0]]
  splits=[(tr[a],tr[b]) for a,b in TimeSeriesSplit(n_splits=3,test_size=36,gap=1).split(tr)]
  for model,cand in grid.items():
   scores=[[roc_auc_score(y[v],fit_predict(x,t,v,model,q)[0]) for t,v in splits] for q in cand]
   means=np.mean(scores,axis=1);sel=int(np.argmax(means));sc,meta=fit_predict(x,tr,te,model,cand[sel],model=='Quantum')
   if meta: diagnostics.append(dict(scenario=name,block=str(ix[left]),config=str(cand[sel]),**meta))
   for q,m,val in zip(cand,means,scores):tt.append(dict(scenario=name,block=str(ix[left]),model=model,config=str(q),selected=q==cand[sel],cv_auc=m,fold_aucs=str(val)))
   for i,v in zip(te,sc): pp.append(dict(scenario=name,block=str(ix[left]),fit_last_origin=str(ix[tr[-1]]),origin=str(ix[i]),target_month=str(ix[i]+1),CAPE_month=str(ix[i]-clag),other_predictor_month=str(ix[i]-1),y=y[i],target_return=d2.target.iloc[i],model=model,score=v))
 df=pd.DataFrame(pp);dd=df.pivot(index='origin',columns='model',values='score'); labels=df.drop_duplicates('origin').set_index('origin').loc[dd.index].y.to_numpy()
 A={model:roc_auc_score(labels,dd[model]) for model in grid}
 W={}
 for model,g in df.groupby('model'):
  b=[(roc_auc_score(z.y,z.score),int(z.y.sum()*(len(z)-z.y.sum()))) for _,z in g.groupby('block') if z.y.nunique()==2]
  W[model]=np.average([a for a,b in b],weights=[b for a,b in b])
 for L in (6,12,18):
  rng=np.random.default_rng(2612041); n=len(labels)
  ids=(rng.integers(0,n,size=(4000,int(np.ceil(n/L))))[:,:,None]+np.arange(L))%n
  ids=ids.reshape(4000,-1)[:,:n]; Y=labels[ids]; P=Y.sum(axis=1); Q=n-P; valid=(P>0)&(Q>0)
  boot={}
  for model in grid:
   ranks=rankdata(dd[model].to_numpy()[ids],axis=1)
   boot[model]=((ranks*Y).sum(axis=1)-P*(P+1)/2)[valid]/(P*Q)[valid]
  results=[(m,A[m],boot[m],.5,True,W[m]) for m in grid]+[(f'Quantum minus {m}',A['Quantum']-A[m],boot['Quantum']-boot[m],0,False,W['Quantum']-W[m]) for m in grid if m!='Quantum']
  ps=np.array([(1+np.sum((ar-est>=est-null) if v else (abs(ar-est)>=abs(est-null))))/(1+len(ar)) for _,est,ar,null,v,_ in results])
  order=np.argsort(ps); ad=np.empty(len(ps));ad[order]=np.minimum(1,np.maximum.accumulate((len(ps)-np.arange(len(ps)))*ps[order]))
  for i,(m,e,b,_,_,w) in enumerate(results):
   lo,hi=np.quantile(b,[.025,.975]);ss.append(dict(scenario=name,block_length=L,comparison=m,AUC_or_difference=e,within_block=w,CI_low=lo,CI_high=hi,p_boot=ps[i],p_holm=ad[i],N=len(labels),positive_n=int(labels.sum())))
 meta=dict(name=name, factors_start=str(f.index[0]),factors_end=str(f.index[-1]),merged_start=str(d.index[0]),merged_end=str(d.index[-1]),origin_start=str(ix[start]),origin_end=str(ix[-1]),target_first=str(ix[start]+1),target_last=str(ix[-1]+1),N=int(len(ix)-start))
 return pp,tt,ss,diagnostics,meta
if __name__=='__main__':
 pars=[('Daily compounded, CAPE lag 1','ff_daily.zip',1),('Official monthly, CAPE lag 1','ff_monthly.zip',1),('Daily compounded, CAPE lag 3','ff_daily.zip',3)]
 with ProcessPoolExecutor(max_workers=3) as pool: out=list(pool.map(scenario,pars))
 for i,k in enumerate(['predictions','tuning','inference','kernel_diagnostics']):
  pd.DataFrame([y for x in out for y in x[i]]).to_csv(O/(k+'.csv'),index=False)
 metadata={'sources':{k:{'url':v,'sha256':hashlib.sha256((C/k).read_bytes()).hexdigest()} for k,v in SOURCES.items()},'scenarios':[x[4] for x in out]}
 (O/'provenance.json').write_text(json.dumps(metadata,indent=2))
 s=pd.read_csv(O/'inference.csv');print(s[s.block_length==12].to_string(index=False),flush=True)
