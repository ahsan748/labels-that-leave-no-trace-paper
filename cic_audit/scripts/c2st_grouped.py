import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, pandas as pd, json
# usage: python c2st_grouped.py FEATURES.csv MANIFEST.csv [OUT_DIR=../results]
from common import load, fingerprint, FEATURE_SETS, LOOKALIKE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
d=load(sys.argv[1],sys.argv[2]); OUT=sys.argv[3] if len(sys.argv)>3 else '../results'; os.makedirs(OUT,exist_ok=True)
feats=FEATURE_SETS['S1_full']; d['fp']=fingerprint(d,3)
def models(): return {'RF':RandomForestClassifier(n_estimators=200,random_state=0,n_jobs=-1,class_weight='balanced'),
 'LR':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced')),
 'kNN':make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=15))}
def cv_auc(X,y,groups,mname,seed=0):
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed); s=np.zeros(len(y))
    for tr,te in cv.split(X,y,groups):
        m=models()[mname].fit(X[tr],y[tr]); s[te]=m.predict_proba(X[te])[:,1]
    return roc_auc_score(y,s)
out={}
for a,t in LOOKALIKE.items():
    sub=d[d.scenario_id.isin([a,t])].reset_index(drop=True); X=sub[feats].fillna(-1).to_numpy(); y=(sub.scenario_id==a).astype(int).to_numpy()
    # time-blocked groups: within each scenario, 5 contiguous blocks by run_idx (session order)
    tb=sub.groupby('scenario_id').run_idx.rank(method='first'); n=sub.groupby('scenario_id').run_idx.transform('size')
    blocks=(sub.scenario_id+'_'+((tb-1)*5//n).astype(int).astype(str)).to_numpy()
    res={}
    for gname,g in [('fingerprint',sub.fp.to_numpy()),('time_block',blocks)]:
        for mn in ['RF','LR','kNN']:
            res[f'{gname}_{mn}']=round(np.mean([cv_auc(X,y,g,mn,s) for s in range(3)]),3)
    # grouped permutation test (RF, fingerprint groups): permute labels across fingerprint groups
    obs=cv_auc(X,y,sub.fp.to_numpy(),'RF',0); rng=np.random.RandomState(0); null=[]
    ug,inv=np.unique(sub.fp.to_numpy(),return_inverse=True); gl=np.array([y[inv==k][0] for k in range(len(ug))])
    for _ in range(100):
        yp=rng.permutation(gl)[inv]; null.append(cv_auc(X,yp,sub.fp.to_numpy(),'RF',0))
    res['perm_p_fp_grouped']=(1+np.sum(np.array(null)>=obs))/101; res['obs_rf']=round(obs,3); res['null_95pct']=round(np.percentile(null,95),3)
    res['n_fp_groups']=int(len(ug)); out[a]=res; print(a,res,flush=True)
json.dump(out,open(os.path.join(OUT,'AUDIT_c2st_grouped.json'),'w'),indent=1)
