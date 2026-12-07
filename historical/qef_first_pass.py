import sys,json,hashlib, pathlib, time
import numpy as np,pandas as pd
from scipy.linalg import hadamard
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score,accuracy_score,balanced_accuracy_score,f1_score
from sklearn.model_selection import TimeSeriesSplit
P=pathlib.Path(sys.argv[1]); O=pathlib.Path(sys.argv[2]); O.mkdir(exist_ok=True)
d=pd.read_csv(P); cols=['CAPE_lag','Rate_lag','SMB_lag','HML_lag','RMW_lag','CMA_lag','MktRF_lag']; raw=['PE10','Long Interest Rate','SMB','HML','RMW','CMA','Mkt-RF']
X=d[cols].to_numpy(); y=d.Target_dir.to_numpy(); dates=pd.PeriodIndex(d.YM,freq='M'); N=len(d)
audit=dict(n=N,start=str(dates[0]),end=str(dates[-1]),no_gaps=bool(np.all(np.diff(dates.asi8)==1)),missing=int(d.isna().sum().sum()),target_shift=bool(np.allclose(d['Target_next_MktRF'][:-1],d['Mkt-RF'][1:])),target_labels=bool(np.array_equal(y,(d.Target_next_MktRF>0).astype(int))),lag_same_month=bool(np.allclose(X,d[raw])),sha256=hashlib.sha256(P.read_bytes()).hexdigest())
assert all(audit[k] for k in ['no_gaps','target_shift','target_labels','lag_same_month'])
assert N==650 and list(d.YM.iloc[[320,519,520,649]])==['1990-03','2006-10','2006-11','2017-08']
def zstates(z,q,ent):
    # Each repetition is H^⊗q then the diagonal product of single/pair phase gates.
    bits=(np.arange(2**q)[:,None] >> np.arange(q)[None,:])&1
    phi=2*z@bits.T
    if ent:
        for j in range(q-1):
            phi+=2*((np.pi-z[:,j])*(np.pi-z[:,j+1]))[:,None]*(bits[:,j]^bits[:,j+1])
    D=np.exp(1j*phi); H=hadamard(2**q)/np.sqrt(2**q)
    return ((D/np.sqrt(2**q))@H)*D
def gram(A,B): return (np.abs(A@B.conj().T)**2).astype(float)
def transform(a,b,q):
    ss=StandardScaler(); A=ss.fit_transform(a); B=ss.transform(b)
    pc=PCA(n_components=q,svd_solver='full'); A=pc.fit_transform(A);B=pc.transform(B)
    mm=MinMaxScaler(feature_range=(0,np.pi));return mm.fit_transform(A),mm.transform(B),float(pc.explained_variance_ratio_.sum())
cfgs=[(3,True),(4,True),(3,False)]
def summary(y,s,h):return [round(float(f(y,x)),6) for f,x in [(roc_auc_score,s),(accuracy_score,h),(balanced_accuracy_score,h),(f1_score,h)]]
def orig(start,quant=True):
    tr,ts=np.arange(start,520),np.arange(520,N); A=X[tr];B=X[ts]; ss=StandardScaler(); a=ss.fit_transform(A);b=ss.transform(B)
    out={}
    for name,m in [('Logistic',LogisticRegression(max_iter=1000)),('RF seed 42',RandomForestClassifier(n_estimators=300,max_depth=4,random_state=42,n_jobs=1)),('RBF probability seed 42',SVC(probability=True,random_state=42))]:
        m.fit(a,y[tr]); out[name]=summary(y[ts],m.predict_proba(b)[:,1],m.predict(b))
    if quant:
        for lab,(q,ent) in zip('ABC',cfgs):
            a,b,vr=transform(A,B,q); v,w=zstates(a,q,ent),zstates(b,q,ent)
            assert np.allclose(np.linalg.norm(v,axis=1),1)
            G,J=gram(v,v),gram(w,v); m=SVC(kernel='precomputed',probability=True,random_state=42).fit(G,y[tr])
            out['Q '+lab]=dict(prob=summary(y[ts],m.predict_proba(J)[:,1],m.predict(J)),decision_auc=roc_auc_score(y[ts],m.decision_function(J)),pca=vr)
    return out
orig_out={'reduced':orig(320),'full':orig(0),'test_positives':int(y[520:].sum())}
print('AUDIT',audit,'ORIGINAL',orig_out,flush=True)
# Four learned families, six inner candidates each. Identical train/test indices for all families.
grid={'Logistic':[.01,.03,.1,.3,1,3],'Forest':[(dep,leaf) for dep in (2,4,8) for leaf in (5,15)],
      'RBF':[(C,g) for C in (.1,1,10) for g in (.1,1)],
      'Quantum':[(q,e,b) for q,e in cfgs for b in (0.25,1.0)]}
def fit_predict(x,tr,te,name,p,diag=False):
    A,B=x[tr],x[te]; tic=time.perf_counter()
    if name=='Forest':
        m=RandomForestClassifier(n_estimators=300,max_depth=p[0],min_samples_leaf=p[1],random_state=42,n_jobs=1).fit(A,y[tr])
        return m.predict_proba(B)[:,1],{}
    if name=='Quantum':
        q,ent,scale=p; a,b,vr=transform(A,B,q)
        v,w=zstates(a*scale,q,ent),zstates(b*scale,q,ent)
        G,J=gram(v,v),gram(w,v); m=SVC(kernel='precomputed',C=1).fit(G,y[tr]); meta={}
        if diag:
            off=G[np.triu_indices(len(tr),1)]; ev=np.linalg.eigvalsh(G); ev=np.maximum(ev,0)
            meta=dict(pca=vr,off_mean=off.mean(),off_sd=off.std(),off_p05=np.quantile(off,.05),off_p50=np.quantile(off,.5),off_p95=np.quantile(off,.95),effective_rank=(ev.sum()**2)/(ev@ev),top_eigen_share=ev[-1]/ev.sum(), gram_bytes=G.nbytes+J.nbytes,elapsed_seconds=time.perf_counter()-tic)
        return m.decision_function(J),meta
    ss=StandardScaler(); a=ss.fit_transform(A);b=ss.transform(B)
    if name=='Logistic':
        m=LogisticRegression(C=p,max_iter=1000).fit(a,y[tr]); return m.decision_function(b),{}
    m=SVC(C=p[0],gamma=p[1]/a.shape[1]).fit(a,y[tr]);return m.decision_function(b),{}
pred_rows=[]; tunings=[]; diag_rows=[]; sums=[]
for delay in [0,1]:
    x=np.vstack([X[[0]],X[:-1]]) if delay else X
    preds={k:np.empty(N-520) for k in grid}; pos=[]
    for left in range(520,N,24):
        tr=np.arange(delay,left-1); te=np.arange(left,min(left+24,N)); pos.extend(te)
        splits=[(tr[a],tr[b]) for a,b in TimeSeriesSplit(n_splits=3,test_size=36,gap=1).split(tr)]
        assert tr[-1]+1<te[0]
        for name,params in grid.items():
            vals=[[roc_auc_score(y[v],fit_predict(x,t,v,name,p)[0]) for t,v in splits] for p in params]
            means=np.mean(vals,axis=1); idx=int(np.argmax(means)); p=params[idx]
            preds[name][te-520],_=fit_predict(x,tr,te,name,p)
            for j,p0 in enumerate(params):
                tunings.append(dict(delay=delay,test_start=d.YM.iloc[left],model=name,config=str(p0),selected=j==idx,inner_mean_auc=means[j],inner_aucs=str(vals[j])))
            if name=='Quantum':
                for p0 in params:
                    _,meta=fit_predict(x,tr,te,name,p0,True)
                    diag_rows.append(dict(delay=delay,test_start=d.YM.iloc[left],train_n=len(tr),config=str(p0),**meta))
    assert pos==list(range(520,N))
    for i in pos: pred_rows.append(dict(delay=delay,feature_month=d.YM.iloc[i-delay],forecast_origin=d.YM.iloc[i],outcome_month=str(dates[i]+1),y=int(y[i]),**{k:preds[k][i-520] for k in grid}))
    yy=y[520:]; rng=np.random.default_rng(2612041+delay)
    for L in [6,12,18]:
        ids=(rng.integers(0,len(yy),size=(4000,int(np.ceil(len(yy)/L))))[:,:,None]+np.arange(L))%len(yy);ids=ids.reshape(4000,-1)[:,:len(yy)]
        # Compute AUC using rank sums on every paired circular-bootstrap resample.
        from scipy.stats import rankdata
        Y=yy[ids]; Pn=Y.sum(axis=1); nn=Y.shape[1]-Pn; keep=(Pn>0)&(nn>0); boot={}
        for k,s in preds.items():
            bs=rankdata(s[ids],axis=1)
            boot[k]=((bs*Y).sum(axis=1)-Pn*(Pn+1)/2)[keep]/(Pn*nn)[keep]
        A={k:roc_auc_score(yy,s) for k,s in preds.items()}; outcomes=[(k,A[k],boot[k],.5) for k in grid]+[(f'Quantum minus {k}',A['Quantum']-A[k],boot['Quantum']-boot[k],0) for k in grid if k!='Quantum']
        ps=np.array([(1+sum(abs(ar-est)>=abs(est-null)))/(1+len(ar)) for _,est,ar,null in outcomes]); order=np.argsort(ps); padj=np.empty(len(ps));padj[order]=np.minimum(1,np.maximum.accumulate((len(ps)-np.arange(len(ps)))*ps[order]))
        for j,(k,est,ar,null) in enumerate(outcomes):
            lo,hi=np.quantile(ar,[.025,.975]); sums.append(dict(delay=delay,block=L,comparison=k,estimate=est,CI_low=lo,CI_high=hi,p_centered=ps[j],p_holm7=padj[j]))
    print('WALK FORWARD',delay,[x for x in sums if x['delay']==delay and x['block']==12],flush=True)
for name,rows in [('predictions',pred_rows),('tuning',tunings),('kernel_diagnostics',diag_rows),('inference',sums)]:pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
(O/'audit_and_reproduction.json').write_text(json.dumps(dict(audit=audit,original=orig_out,metric_order=['AUC','accuracy','balanced_accuracy','F1']),indent=2))

