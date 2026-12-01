import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

COLUMNS=[4+i for i in (2,3,4,7,8,9,11,12,13,14,15,17,20,21)]

def fit_regimes(train):
    ops=StandardScaler().fit_transform(train[:,2:5]); regime=KMeans(n_clusters=6,n_init=10,random_state=170).fit_predict(ops)
    levels=train[:,COLUMNS]
    scale=StandardScaler().fit(levels);z=scale.transform(levels)
    centers=np.stack([z[regime==j].mean(0) for j in range(6)])
    keep=train[:,1]<=30
    normal=np.stack([levels[keep & (regime==j)].mean(0) for j in range(6)])
    deviation=np.stack([levels[keep & (regime==j)].std(0) for j in range(6)])
    deviation=np.maximum(deviation,scale.scale_*1.e-3)
    out={'scale':scale,'centers':centers,'early_means':normal,'early_sds':deviation}
    mapped=classify_regimes(out,levels)
    return out,{'training_classification_accuracy':float(np.mean(mapped==regime)),
                'early_training_rows_by_regime':[int(sum(keep & (regime==j))) for j in range(6)]}

def classify_regimes(model, levels):
    z=model['scale'].transform(levels)
    return np.stack([np.mean((z-c)**2,axis=1) for c in model['centers']],axis=1).argmin(1)

def build_windows(raw, training):
    units,windows,ages,observed=[],[],[],[]
    for ident in np.unique(raw[:,0]).astype(int):
        a=raw[raw[:,0]==ident]; assert np.array_equal(a[:,1],np.arange(1,len(a)+1))
        endpoints=range(30,len(a)+1,5) if training else [len(a)]
        for k in endpoints:
            w=a[max(k-30,0):k,COLUMNS]; w=np.concatenate((np.repeat(w[:1],30-len(w),axis=0),w)) if len(w)<30 else w
            units.append(ident);windows.append(w);ages.append(k)
            if training:observed.append(min(125,len(a)-k))
    return np.array(units),np.asarray(windows),np.asarray(ages),np.asarray(observed)

def describe(model,windows,age,corrected):
    levels=windows.reshape(-1,14)
    if corrected:
        j=classify_regimes(model,levels)
        x=((levels-model['early_means'][j])/model['early_sds'][j]).reshape(windows.shape)
    else:x=model['scale'].transform(levels).reshape(windows.shape)
    return np.column_stack((age,x.mean(1),x.std(1),x[:,:5].mean(1),x[:,-5:].mean(1),x[:,-5:].mean(1)-x[:,:5].mean(1)))

def models(raw,ids):
    available=raw[np.isin(raw[:,0],ids)]
    nuisance,fitlog=fit_regimes(available)
    units,x,ages,y=build_windows(available,True)
    counts=np.bincount(units);weights=1./counts[units]
    state={'normalization':nuisance}
    for name in ('raw','within_regime'):
        feat=describe(nuisance,x,ages,name=='within_regime')
        state[name]=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=3,random_state=170,n_jobs=2).fit(feat,y,sample_weight=weights)
        state[name].n_jobs=1
    return state,{**fitlog,'n_windows':len(y),'n_engines':len(set(units)),'regressor_fits':2}

def predict(state,x,ages):
    return {k:state[k].predict(describe(state['normalization'],x,ages,k=='within_regime')) for k in ('raw','within_regime')}
