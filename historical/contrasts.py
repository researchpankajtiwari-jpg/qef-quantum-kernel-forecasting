"""Exploratory all-pair historical comparisons on common dates, with Holm adjustment."""
import itertools
from pathlib import Path
from scipy.stats import rankdata
base=Path(__file__).with_name('qef_first_pass.py').read_text()
exec(base.split('orig_out=')[0])
def inference(scores, labels, name, all_pairs):
    n=len(labels)
    rng=np.random.default_rng(2612041)
    ids=((rng.integers(n,size=(4000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(4000,-1)[:,:n]
    u=labels[ids]; pos=u.sum(1); neg=n-pos; ok=(pos>0)&(neg>0)
    values={}; draws={}
    for model, score in scores.items():
        values[model]=roc_auc_score(labels,score)
        ranks=rankdata(score[ids],axis=1)
        draws[model]=((ranks*u).sum(1)-pos*(pos+1)/2)[ok]/(pos*neg)[ok]
    pairs=list(itertools.combinations(scores,2)) if all_pairs else [(m,'RBF') for m in scores if m!='RBF']
    tests=[(m,values[m],draws[m],.5) for m in scores]+[(a+' minus '+b,values[a]-values[b],draws[a]-draws[b],0) for a,b in pairs]
    rows=[]
    for m,est,boot,null in tests:
        lo,hi=np.quantile(boot,[.025,.975])
        rows.append(dict(comparison=m,estimate=est,lower=lo,upper=hi,p=(1+np.sum(abs(boot-est)>=abs(est-null)))/(len(boot)+1)))
    t=pd.DataFrame(rows).sort_values('p');t['p_holm']=np.minimum(1,np.maximum.accumulate(t.p.to_numpy()*np.arange(len(t),0,-1)));t.to_csv(O/(name+'.csv'),index=False)
for start in (320,0):
    train=np.arange(start,520); test=np.arange(520,N); sc=StandardScaler().fit(X[train])
    a,b=sc.transform(X[train]),sc.transform(X[test])
    scores={}
    for label,model in [('Logistic',LogisticRegression(max_iter=1000)),('Forest',RandomForestClassifier(n_estimators=300,max_depth=4,random_state=42,n_jobs=1)),('RBF',SVC(probability=True,random_state=42))]:
        scores[label]=model.fit(a,y[train]).predict_proba(b)[:,1]
    for label,(q,e) in zip('ABC',cfgs):
        u,v,_=transform(X[train],X[test],q); u,v=zstates(u,q,e),zstates(v,q,e)
        model=SVC(kernel='precomputed',probability=True,random_state=42).fit(gram(u,u),y[train])
        scores[label]=model.predict_proba(gram(v,u))[:,1]
    inference(scores,y[test],'single_split_'+str(len(train)),True)
fixed=pd.read_csv(O/'fixed_bandwidth_predictions.csv'); scores={f'{c}-{s}':g.sort_values('origin').score.to_numpy() for (c,s),g in fixed.groupby(['circuit','scale'])}
scores['RBF']=pd.read_csv(O/'predictions.csv').query('delay==0').sort_values('forecast_origin').RBF.to_numpy()
inference(scores,y[520:],'fixed_bandwidth_inference',False)
