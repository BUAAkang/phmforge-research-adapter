from pathlib import Path
import json
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
from scipy.signal import hilbert
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from phmforge_fault_mcp20261119 import features as whole_features
from study_config import NATIVE, sha as digest
UP=NATIVE/"released_fault/MENDELEY"

VIEWS=('whole','local_spectrum','local_envelope')

def describe(signal):
    whole=np.asarray(whole_features(signal),dtype=np.float32)
    length=2048;blocks=signal[:len(signal)//length*length].reshape(-1,length)
    centered=blocks-blocks.mean(axis=1,keepdims=True); spec=np.fft.rfft(centered*np.hanning(length),axis=1)
    energy=abs(spec)**2; relative=energy/(energy.sum(1,keepdims=True)+1e-24)
    bands=np.stack([b.sum(1) for b in np.array_split(relative[:,1:],16,axis=1)],axis=1)
    spread=np.sqrt(np.mean(centered**2,axis=1)); standardized=centered/np.maximum(spread[:,None],1e-12)
    moments=np.column_stack((np.log1p(spread), abs(standardized).max(1), (standardized**4).mean(1)))
    summarize=lambda x:np.quantile(x,[.25,.5,.90],axis=0).ravel()
    local=np.r_[whole,summarize(np.column_stack((moments,np.log(bands+1e-12))))]
    freq=np.fft.rfftfreq(length)*2;mod=[]
    for lo,hi in ((.10,.30),(.30,.55),(.55,.90)):
        carrier=np.fft.irfft(spec*((freq>=lo)&(freq<hi)),n=length,axis=1)
        env=abs(hilbert(carrier,axis=1)); env-=env.mean(axis=1,keepdims=True)
        power=abs(np.fft.rfft(env*np.hanning(length),axis=1))**2;power/=power[:,1:].sum(1,keepdims=True)+1e-24
        edges=(1,3,7,15,31,63,127,255,512)
        mod.append(summarize(np.column_stack([np.log(power[:,l:h].sum(1)+1e-12) for l,h in zip(edges,edges[1:])])))
    result={'whole':whole,'local_spectrum':local,'local_envelope':np.concatenate([local,*mod])}
    assert all(np.isfinite(a).all() for a in result.values());return result

def read_signals(meta, part):
    receipt=meta['released_splits'][part]; source=Path(receipt['source']); compact=UP/'MENDELEY'/(part+'.npz')
    assert digest(source)==receipt['source_sha256'] and digest(compact)==receipt['feature_file_sha256']
    # Parse only identity and measured input signal. Target and speed metadata never enter candidate feature extraction.
    reader=csv.open_csv(source,read_options=csv.ReadOptions(block_size=16<<20,use_threads=False),
        convert_options=csv.ConvertOptions(include_columns=['row_id','features'],column_types={'row_id':pa.string(),'features':pa.string()}))
    assert reader.schema.names==['row_id','features']; rows={}; lengths={}
    for batch in reader:
        for k,v in zip(batch.column(0).to_pylist(),batch.column(1).to_pylist(),strict=True):
            s=np.array(json.loads(v),dtype=np.float64); assert k not in rows and np.isfinite(s).all() and s.ndim==1
            rows[k]=describe(s);lengths[k]=len(s)
    with np.load(compact,allow_pickle=False) as z:
        ids=z['sample_ids'].astype(str); assert set(ids)==set(rows)
        assert np.array_equal(np.stack([rows[k]['whole'] for k in ids]),z['features'])
        if part=='test':assert 'labels' not in z
    return ids,{m:np.stack([rows[k][m] for k in ids]) for m in VIEWS},lengths

def learners():
    return {'lda':make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')),
            'svm':make_pipeline(StandardScaler(),SVC(C=1.,gamma='scale'))}
