from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from temporal_lab.config import Config
from temporal_lab.data import forecast_windows
from temporal_lab.baselines import seasonal, calibrated_baseline
from temporal_lab.metrics import forecast_metrics, mase_denominator, circular_block_interval
from temporal_lab.experiment import run
from temporal_lab.report import render


def test_seasonal_naive_is_observed_past_only():
    x=np.arange(30).reshape(2,15)
    np.testing.assert_array_equal(seasonal(x,3,7),x[:,8:11])
    with pytest.raises(ValueError):seasonal(x,3,2)


def test_known_metrics():
    y=np.array([[1.,2.]])
    q=np.array([[[0.,1.,2.],[0.,1.,3.]]])
    m=forecast_metrics(y,q,2.)
    assert m["mae"]==.5 and m["mase"]==.25 and m["coverage_80"]==1.
    assert m["rmse"]==pytest.approx(np.sqrt(.5))
    assert m["interval_width"]==2.5


def test_bad_quantiles():
    with pytest.raises(ValueError):forecast_metrics(np.ones((2,2)),np.ones((2,3)),1)
    with pytest.raises(ValueError):forecast_metrics(np.ones((1,1)),np.array([[[3.,2.,1.]]]),1)
    with pytest.raises(ValueError):forecast_metrics(np.ones((1,1)),np.ones((1,1,3)),0)


def test_mase_only_training_values():
    assert mase_denominator(np.arange(10),2)==2.
    with pytest.raises(ValueError):mase_denominator(np.ones(10),2)
    with pytest.raises(ValueError):mase_denominator(np.arange(3),3)


def test_paired_bootstrap_constant_difference():
    a=circular_block_interval(np.full(14,12.),replicates=100)
    assert a["lo"]==a["hi"]==a["difference_mae"]==12.
    with pytest.raises(ValueError):circular_block_interval([1,2],block=3)


@pytest.mark.parametrize("name",["ridge","persistence","daily_naive","seasonal_naive"])
def test_baseline_does_not_use_test_labels(name):
    cfg=replace(Config(),context=24,horizon=6,season=24,patch=4)
    v=np.sin(np.arange(240)*.3)*10+100
    a=forecast_windows(v,0,120,24,6,4);b=forecast_windows(v,120,180,24,6,6);c=forecast_windows(v,180,240,24,6,6)
    before=calibrated_baseline(name,a,b,c,cfg)
    changed=replace(c,y=c.y+100000)
    np.testing.assert_allclose(before,calibrated_baseline(name,a,b,changed,cfg))
    assert np.all(before[...,0]<=before[...,1]) and np.all(before[...,1]<=before[...,2])


def test_reference_artifacts_consistent():
    root=Path(__file__).resolve().parents[1]/"reports"/"reference"
    if not (root/"manifest.json").exists():pytest.skip("Reference outputs not included")
    import json
    m=json.loads((root/"manifest.json").read_text())
    predictions=pd.read_csv(root/"predictions.csv")
    scores=pd.read_csv(root/"metrics.csv")
    assert len(predictions)==m["prediction_rows"]
    assert len(scores)==m["completed_fits"]
    for k,p in predictions.groupby(["model","seed","fraction"]):
        p=p.sort_values(["origin","horizon"])
        y=p.actual.to_numpy().reshape(-1,48)
        q=p[["q10","q50","q90"]].to_numpy().reshape(-1,48,3)
        result=forecast_metrics(y,q,m["mase_scale"])
        row=scores[(scores.model==k[0])&(scores.seed==k[1])&(scores.fraction==k[2])].iloc[0]
        for name,value in result.items():assert value==pytest.approx(row[name],rel=1e-7)
    ckpt=torch.load(root/"pretrained_encoder.pt",map_location="cpu",weights_only=True)
    assert sum(v.numel() for v in ckpt["encoder"].values())==39888


def test_smoke_end_to_end(tmp_path):
    cfg=Config.from_json(Path(__file__).resolve().parents[1]/"configs"/"smoke.json")
    m=run(cfg,tmp_path,"cpu")
    assert m["completed_fits"]==8 and m["prediction_rows"]==5376
    render(tmp_path)
    assert (tmp_path/"report.html").stat().st_size>10000
    assert len(list((tmp_path/"figures").glob("*.png")))==7
    assert pd.read_csv(tmp_path/"history.csv").shape[0]==10
