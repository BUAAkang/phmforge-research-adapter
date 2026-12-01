"""Additional MCP endpoints. Train from public splits and run live inference in the requesting episode."""
import sys
import time
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
from mcp.server.fastmcp import FastMCP
from study_config import DESIGN, NATIVE, append, fingerprint, read, save, sha
from phmforge_battery_mcp20261119 import audited

def register_predictions(root,cfg,model_digest,input_digest,values):
    spec=cfg["batch"]
    assert spec["input_sha"]==input_digest and values and len(values)==len({str(k) for k,_ in values})
    records=[{spec["identity"]:key,spec["value"]:value} for key,value in values]
    name="predictions_"+fingerprint([model_digest,input_digest,records])[:12]+".json"
    path=root/"backend_artifacts"/spec["artifact_dir"]/name
    pack={"input_sha256":input_digest,"checkpoint_sha256":model_digest,"predictions":records}
    save(path,pack)
    append(path.parent/"submission_handles.jsonl",{"name":name,"input_sha256":input_digest})
    return {"prediction_artifact":name,"artifact":str(path),"input_sha256":input_digest,"row_count":len(records),
            "checkpoint_sha256":model_digest,"actual_model_forward":True}

def engine_service(root,cfg,obs,model_dir):
    from regime_numerics import build_windows, describe, models
    from real_rul_model import development_windows
    ds=cfg["dataset_alias"]["dataset"]
    folder=NATIVE/"cmapss"/ds/ds
    assert sha(folder/"training_config.json")==obs["training_config_sha256"]
    settings=read(folder/"training_config.json")
    cached=None
    def predict_operating_regime_rul(split: Literal["val","test"]="test")->dict:
        """Fit a condition-normalized ExtraTrees RUL predictor on this fleet's training engines. Return paired held-out development errors on val, or an inspectable all-engine prediction_artifact on test. No external labels required."""
        nonlocal cached
        if cached is None:
            source=folder/"train.txt"
            assert obs["test_label_files_staged"]==0 and sha(source)==obs["splits"]["train"]["sha256"]
            raw=np.loadtxt(source)
            ids,held=settings["train_engine_ids"],settings["validation_engine_ids"]
            assert not set(ids)&set(held) and set(ids)|set(held)==set(raw[:,0].astype(int))
            started=time.monotonic()
            state,training=models(raw,ids)
            file=model_dir/"operating_regime.joblib"
            joblib.dump(state,file,compress=1)
            vx,vy,vrows=development_windows(raw,held,settings,validation=True)
            units=np.array([r["unit_id"] for r in vrows])
            age=np.array([r["endpoint_cycle"] for r in vrows])
            checked={}
            for name in ("raw","within_regime"):
                y=state[name].predict(describe(state["normalization"],vx,age,name=="within_regime"))
                d=y-vy
                checked[name]={"mae":float(np.mean([abs(d[units==u]).mean() for u in set(units)])),
                               "rmse":float(np.sqrt(np.mean([(d[units==u]**2).mean() for u in set(units)])))}
            evidence={"dataset":ds,"training_sha256":sha(source),"validation_units":len(held),"fit_units":len(ids),
                      "validation_windows":len(vy),"validation_group_overlap":0,"real_fits":training["regressor_fits"],
                      "training":training,"group_equal_validation":checked,"fit_seconds":time.monotonic()-started,"model_sha256":sha(file)}
            save(model_dir/"fit.json",evidence)
            cached=joblib.load(file),evidence
        state,evidence=cached
        if split=="val":return dict(evidence,split="val")
        path=folder/"test.txt"
        h=sha(path); assert h==obs["splits"]["test"]["sha256"]
        ids,w,age,_=build_windows(np.loadtxt(path),False)
        y=state["within_regime"].predict(describe(state["normalization"],w,age,True))
        assert np.isfinite(y).all() and (y>=0).all()
        result=register_predictions(root,cfg,evidence["model_sha256"],h,list(zip(ids.astype(int).tolist(),y.tolist(),strict=True)))
        return {**result,"model":"operating-regime ExtraTrees","group_equal_validation":evidence["group_equal_validation"],
                "split":"test","preview":[{"unit_id":int(ids[i]),"predicted_rul":float(y[i])} for i in np.argsort(y,kind="stable")[:5]]}
    return [predict_operating_regime_rul]

def bearing_service(root,cfg,obs,model_dir):
    from bearing_numerics import UP,learners,read_signals
    cached=None
    def classify_bearing_envelope(split: Literal["val","test"]="test")->dict:
        """Fit a shrinkage LDA on local envelope spectra of the training vibrations. Return held-out validation accuracy on val, or registered predictions for every bearing test row on test."""
        nonlocal cached
        if cached is None:
            started=time.monotonic()
            assert obs["test_label_files_staged"]==0
            ids,x,_=read_signals(obs,"train")
            with np.load(UP/"MENDELEY/train.npz",allow_pickle=False) as z:
                assert np.array_equal(ids,z["sample_ids"].astype(str))
                model=learners()["lda"].fit(x["local_envelope"],z["labels"].astype(str))
            vi,v,_=read_signals(obs,"val")
            with np.load(UP/"MENDELEY/val.npz",allow_pickle=False) as z:
                assert np.array_equal(vi,z["sample_ids"].astype(str))
                predicted=model.predict(v["local_envelope"]).astype(str)
                correct=int(np.count_nonzero(predicted==z["labels"].astype(str)))
            file=model_dir/"envelope_lda.joblib";joblib.dump(model,file)
            evidence={"training_recordings":len(ids),"validation_recordings":len(vi),"correct":correct,"validation_accuracy":correct/len(vi),
                      "real_fits":1,"training_input_sha256":obs["released_splits"]["train"]["source_sha256"],
                      "model_sha256":sha(file),"fit_seconds":time.monotonic()-started}
            save(model_dir/"fit.json",evidence);cached=joblib.load(file),evidence
        model,evidence=cached
        if split=="val":return dict(evidence,split="val")
        ids,x,_=read_signals(obs,"test")
        y=model.predict(x["local_envelope"]).astype(str)
        h=obs["released_splits"]["test"]["feature_file_sha256"]
        result=register_predictions(root,cfg,evidence["model_sha256"],h,list(zip(ids.tolist(),y.tolist(),strict=True)))
        return {**result,"model":"local envelope spectrum LDA","validation_correct":evidence["correct"],
                "validation_recordings":evidence["validation_recordings"],"split":"test"}
    return [classify_bearing_envelope]

def trend_service(root,cfg,obs,model_dir):
    from probe import cross_sensor
    p=root/"engine_observation/prefixes.npy"
    assert sha(p)==obs["prefix_observation_sha256"] and obs["target_label_files_staged"]==0
    waves=np.load(p,allow_pickle=False)
    assert waves.shape==(10,60,33)
    level=DESIGN/"states/engine_trend_level.joblib"
    meta=read(DESIGN/"source_probe_results.json")["families"]["engine_trend"]
    assert sha(level)==meta["states"]["level"]["sha256"]
    def classify_cross_sensor_trend()->dict:
        """Infer the joint qualitative condition and annotated failure-probability range from the ten observed prefixes using cross-channel correlations and RMS. An alternative to the usual trend head."""
        x=cross_sensor(waves,False)
        code=str(joblib.load(level).predict(np.concatenate((x.mean(0),x[-1]-x[0]))[None]).item())
        condition,risk=code.split("|")
        return {"qualitative_condition":condition,"failure_probability_range":risk,"observed_prefixes":len(waves),
                "actual_model_forward":True,"model":"cross-channel level Ridge","checkpoint_sha256":sha(level),
                "training_source_groups":meta["states"]["level"]["fit_groups"],"observed_input_sha256":sha(p),
                "scope":"Predicts published annotation bins; the range is not a calibrated probability for a physical engine."}
    return [classify_cross_sensor_trend]

def main():
    root=Path(sys.argv[1]);kind=sys.argv[2]
    home=root/"additional_backend";home.mkdir(exist_ok=True)
    cfg,obs=read(root/"r1_tools.json"),read(root/"OBSERVATIONS.json")
    server=FastMCP("PHM measured numerical tools",log_level="WARNING")
    functions={"rul":engine_service,"bearing":bearing_service,"trend":trend_service}[kind](root,cfg,obs,home)
    for f in functions:server.add_tool(audited(f,root/"mcp_calls.jsonl"),name=f.__name__)
    server.run(transport="stdio")

if __name__=="__main__":main()
