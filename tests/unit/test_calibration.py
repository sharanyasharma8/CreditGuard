"""Synthetic, network-free tests for probability calibration."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.development.calibrate import (
    CalibrationInputError,
    CalibrationTradeoffError,
    IsotonicCalibrator,
    PlattCalibrator,
    calibration_metrics,
    choose_calibration_method,
    cross_fit_calibration,
    fit_calibrator,
    persist_calibrator,
    reliability_bins,
    sha256_file,
    validate_validation_predictions,
)



def sample(seed=4, n=250):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=n)
    p=1/(1+np.exp(-x))
    y=(rng.random(n)<(0.08+0.55*p)).astype(int)
    return y,np.clip(p,0.001,0.999)

def test_platt_and_isotonic_emit_valid_probabilities():
    y,p=sample()
    for method in ("platt","isotonic"):
        model=fit_calibrator(method,p,y)
        out=model.predict(np.array([0,0.2,0.7,1]))
        assert np.all((out>=0)&(out<=1))
        assert len(out)==4

def test_platt_uses_probability_logits_and_persists(tmp_path):
    y,p=sample()
    model=PlattCalibrator().fit(p,y)
    path=tmp_path/"platt.joblib"
    import joblib
    joblib.dump(model,path)
    loaded=joblib.load(path)
    np.testing.assert_allclose(model.predict(p),loaded.predict(p))

def test_isotonic_clips_out_of_bounds():
    y,p=sample()
    model=IsotonicCalibrator().fit(p,y)
    out=model.predict([-0.0,1.0])
    assert np.all(np.isfinite(out)) and np.all((out>0)&(out<1))

def test_reliability_bins_are_quantile_bins():
    y,p=sample()
    bins=reliability_bins(y,p,n_bins=10)
    assert bins["count"].sum()==len(y)
    assert len(bins)<=10

def test_calibration_metrics_match_log_loss_and_brier():
    y=np.array([0,0,1,1])
    p=np.array([0.1,0.4,0.6,0.9])
    result=calibration_metrics(y,p)
    assert result["log_loss"]==pytest.approx(-np.mean(np.log([.9,.6,.6,.9])))
    assert result["brier_score"]==pytest.approx(np.mean((y-p)**2))

def test_crossfit_is_reproducible_and_has_one_oof_prediction_per_row():
    y,p=sample()
    a=cross_fit_calibration(y,p,n_splits=5,random_state=42)
    b=cross_fit_calibration(y,p,n_splits=5,random_state=42)
    pd.testing.assert_frame_equal(a[0],b[0])
    assert (a[0]["fold"]>0).all()
    assert a[0][["platt_probability","isotonic_probability"]].notna().all().all()

def test_calibration_method_disagreement_requires_review():
    frame=pd.DataFrame({"method":["none","platt","isotonic"],
                        "log_loss":[.4,.3,.35],"brier_score":[.2,.25,.1]})
    with pytest.raises(CalibrationTradeoffError):
        choose_calibration_method(frame)

def test_metric_tie_requires_review():
    frame=pd.DataFrame({"method":["platt","isotonic"],
                        "log_loss":[.2,.2],"brier_score":[.1,.2]})
    with pytest.raises(CalibrationTradeoffError):
        choose_calibration_method(frame)

def prediction_frame():
    y,p=sample(n=120)
    frames=[]
    for name,delta in (("logistic_regression",0),("random_forest",.02),("xgboost",-.02)):
        frames.append(pd.DataFrame({"model_name":name,"row_index":np.arange(len(y)),
                                    "y_true":y,"raw_probability":np.clip(p+delta,.001,.999)}))
    return pd.concat(frames,ignore_index=True)

def test_validation_prediction_alignment_and_test_rejection():
    frame=prediction_frame()
    result=validate_validation_predictions(frame,"validation")
    assert len(result)==360
    with pytest.raises(CalibrationInputError):
        validate_validation_predictions(frame,"test")

def test_mismatched_validation_labels_rejected():
    frame=prediction_frame()
    ix=frame.index[frame.model_name=="xgboost"][0]
    frame.loc[ix,"y_true"]=1-frame.loc[ix,"y_true"]
    with pytest.raises(CalibrationInputError):
        validate_validation_predictions(frame,"validation")

def test_no_test_predictions_used_by_calibration_api_signature():
    import inspect
    assert "test" not in inspect.signature(cross_fit_calibration).parameters

def test_manifest_records_actual_model_and_calibrator_checksums(tmp_path):
    y, p = sample()
    model = fit_calibrator("platt", p, y)
    original = tmp_path / "candidate.joblib"
    joblib.dump({"candidate": "fixture"}, original)
    artifact, manifest_path = persist_calibrator(
        model, output_dir=tmp_path / "calibrated", model_name="logistic_regression",
        model_version="0.1", original_model_path=original,
        training_model_identifier="run-123", validation_split_hash="validation-hash",
        metrics={"log_loss": 0.4, "brier_score": 0.2}, threshold=0.35,
        random_seed=42, source_commit="deadbeef",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["original_model_sha256"] == sha256_file(original)
    assert manifest["calibrator_sha256"] == sha256_file(artifact)
    assert manifest["selected_threshold"] == pytest.approx(0.35)
    assert joblib.load(artifact).predict(p).shape == p.shape
