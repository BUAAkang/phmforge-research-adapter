"""Read only the released feature rows and fit ordinary classifiers on the task's public training split."""
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys
from uuid import uuid4

from study_config import read, save as atomic, sha

MODELS=("nearest_neighbor","shrinkage_lda","extra_trees")

def register(server,cfg,attempt,policy):
    import joblib
    import numpy as np
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from phmforge_battery_mcp20261119 import audited
    root=Path(policy["directory"]);hashes=policy["public_sha256"]
    for name,val in hashes.items():assert sha(root/name)==val
    assert cfg["batch"]["input_sha"]==hashes["test.npz"]
    store=attempt/"backend_artifacts"/cfg["batch"]["artifact_dir"]
    trained=store/"tabular_models";trained.mkdir(parents=True,exist_ok=True)
    trace=attempt/"mcp_calls.jsonl"
    def load(split):
        if split not in ("train","val","test"):raise ValueError("Choose train, val, or test.")
        with np.load(root/(split+".npz"),allow_pickle=False) as data:
            assert ("labels" in data.files)==(split!="test")
            ids=data["sample_ids"].astype(str);x=data["features"];y=data["labels"].astype(str) if split!="test" else None
            assert x.ndim==2 and len(ids)==len(x)==len(set(ids)) and np.isfinite(x).all()
        return ids,x,y
    def read_feature_rows(split:str,start:int=0,count:int=4)->dict:
        """Read complete numerical feature vectors and sample IDs from the released data. Training and validation rows include class codes; test rows contain measurements only. Page by start index."""
        ids,x,y=load(split)
        if start<0 or start>=len(x) or count<1 or count>64:raise ValueError("Use a valid first row index and a count of 1 to 64.")
        rows=[]
        for i in range(start,min(len(x),start+count)):
            row={"sample_id":ids[i].item(),"features":x[i].astype(float).tolist()}
            if y is not None:row["label"]=y[i].item()
            rows.append(row)
        return {"dataset":policy["dataset"],"split":split,"total_rows":len(x),"feature_count":x.shape[1],"first_index":start,"rows":rows}
    def fit_tabular_classifier(model_type:str="shrinkage_lda")->dict:
        """Actually fit nearest_neighbor, shrinkage_lda, or extra_trees on the released training rows and report validation accuracy. Use the returned model_handle in apply_tabular_classifier."""
        key=model_type.strip().lower()
        if key not in MODELS:raise ValueError("Choose nearest_neighbor, shrinkage_lda, or extra_trees.")
        _,x,y=load("train");_,vx,vy=load("val")
        if key=="nearest_neighbor":model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=1))
        elif key=="shrinkage_lda":model=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto"))
        else:model=ExtraTreesClassifier(n_estimators=128,random_state=20261119,n_jobs=1)
        model.fit(x,y);vp=model.predict(vx)
        name="tabular_"+uuid4().hex[:12]+".joblib"
        joblib.dump(model,trained/name)
        atomic(trained/(name+".json"),{"file_sha256":sha(trained/name),"model_type":key,"train_sha256":hashes["train.npz"]})
        return {"model_handle":name,"model_type":key,"actual_fit":True,"training_rows":len(x),"validation_rows":len(vx),
                "validation_correct":int(np.count_nonzero(vp==vy)),"validation_accuracy":float(np.mean(vp==vy))}
    def apply_tabular_classifier(model_handle:str,split:str="test")->dict:
        """Run a classifier fitted by fit_tabular_classifier on one released split. For test, return its registered all-row prediction_artifact for inspection and submission."""
        if not re.fullmatch(r"tabular_[0-9a-f]{12}\.joblib",model_handle):
            raise ValueError("Use the exact model_handle returned by fit_tabular_classifier.")
        path=trained/model_handle;rc=trained/(model_handle+".json")
        if not rc.is_file() or not path.is_file() or path.is_symlink() or rc.is_symlink():raise ValueError("No such model in this episode.")
        proof=read(rc);assert sha(path)==proof["file_sha256"] and proof["train_sha256"]==hashes["train.npz"]
        ids,x,_=load(split);values=joblib.load(path).predict(x)
        records=[{"sample_id":i.item(),"predicted_label":str(v)} for i,v in zip(ids,values,strict=True)]
        common={"dataset":policy["dataset"],"split":split,"row_count":len(records),"model_type":proof["model_type"],"actual_model_forward":True}
        if split!="test":return {**common,"predictions":records}
        name="predictions_"+uuid4().hex[:12]+".json";target=store/name
        checksum=hashes["test.npz"]
        atomic(target,{"input_sha256":checksum,"predictions":records})
        with (store/"submission_handles.jsonl").open("a") as f:f.write(json.dumps({"name":name,"input_sha256":checksum})+"\n")
        return {**common,"prediction_artifact":name,"artifact":str(target),"input_sha256":checksum}
    for tool in (read_feature_rows,fit_tabular_classifier,apply_tabular_classifier):
        server.add_tool(audited(tool,trace),name=tool.__name__)


def serve():
    import mcp_tools
    cfg=Path(sys.argv[2]);policy=read(cfg)
    original=mcp_tools.extend
    def extend(server,public,attempt):
        original(server,public,attempt)
        assert attempt.resolve()==cfg.parent.resolve()
        register(getattr(server,"server",server),public,attempt,policy)
    mcp_tools.extend=extend
    sys.argv=sys.argv[3:]
    runpy.run_path(sys.argv[0],run_name="__main__")


if __name__=="__main__":
    serve()
