import pathlib
# Matched-PCA sensitivity: tied features, dates, training folds and candidate budget.
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
base=pathlib.Path(__file__).with_name('qef_first_pass.py').read_text()
exec(base.split('orig_out=')[0])
rr=[]; dd=[]
configs=[(q,e,s) for q,e in cfgs for s in (.125,.25,.5,1.,2.)]
for delay in (0,1):
 x=np.vstack([X[[0]],X[:-1]]) if delay else X
 for left in range(520,N,24):
  tr=np.arange(delay,left-1); te=np.arange(left,min(left+24,N))
  splits=[(tr[a],tr[b]) for a,b in TimeSeriesSplit(n_splits=3,test_size=36,gap=1).split(tr)]
  for k,(q,ent) in enumerate(cfgs):
   def calc(t,v,choice,name):
    a,b,_=transform(x[t],x[v],q)
    if name=='Q':
     V,W=zstates(a*choice,q,ent),zstates(b*choice,q,ent)
     m=SVC(C=1,kernel='precomputed').fit(gram(V,V),y[t]);return m.decision_function(gram(W,V))
    m=SVC(C=1,gamma=choice/q).fit(a,y[t]);return m.decision_function(b)
   for name,choices in [('Q',[.125,.25,.5,1.,2.]),('RBF',[.015625,.0625,.25,1.,4.])]:
    vals=[np.mean([roc_auc_score(y[v],calc(t,v,u,name)) for t,v in splits]) for u in choices]
    ix=int(np.argmax(vals)); ss=calc(tr,te,choices[ix],name)
    for i,s in zip(te,ss):rr.append(dict(delay=delay,block=d.YM.iloc[left],model=name,circuit='ABC'[k],date=d.YM.iloc[i],score=s,y=y[i],chosen=choices[ix]))
    for u,v in zip(choices,vals):dd.append(dict(delay=delay,block=d.YM.iloc[left],model=name,circuit='ABC'[k],param=u,validation_AUC=v))
df=pd.DataFrame(rr);df.to_csv(O/'matched_pca_predictions.csv',index=False);pd.DataFrame(dd).to_csv(O/'matched_pca_tuning.csv',index=False)
ag=[]
for (delay,circuit,model),g in df.groupby(['delay','circuit','model']):
 w=[(roc_auc_score(z.y,z.score),int(z.y.sum()*(len(z)-z.y.sum()))) for _,z in g.groupby('block') if z.y.nunique()==2]
 ag.append(dict(delay=delay,circuit=circuit,model=model,pooled_AUC=roc_auc_score(g.y,g.score),within_block_AUC=np.average([a for a,b in w],weights=[b for a,b in w])))
pd.DataFrame(ag).to_csv(O/'matched_pca_summary.csv',index=False);print(pd.DataFrame(ag).to_string(index=False))

