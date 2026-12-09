from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from temporal_lab.config import Config
from temporal_lab.data import (Series, load_reference_data, forecast_windows, source_splits,
                               target_splits, label_subset, patch_windows)


def series(values):
    return Series("fixture",pd.date_range("2000-01-01",periods=len(values),freq="h"),np.array(values,dtype=float),"unit","fixture")


@pytest.mark.parametrize("kwargs", [dict(context=335), dict(width=47), dict(mask_ratio=0),
                                     dict(horizon=337), dict(label_fractions=(0,)),
                                     dict(seeds=(1,1)), dict(source_train_fraction=1),
                                     dict(target_val_fraction=.5),dict(batch_size=0)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_real_data_counts_and_source_cutoff():
    sources,target=load_reference_data()
    assert len(sources)==5
    assert sum(len(s.values) for s in sources)==15803
    assert len(target.values)==4032
    assert target.dates[0]==pd.Timestamp("2000-06-05")
    assert all(s.dates[-1]<target.dates[0] for s in sources)
    assert len({s.fingerprint() for s in [*sources,target]})==6
    assert target.values[0]==22262


def test_invalid_series():
    with pytest.raises(ValueError):
        series([1,np.nan])
    with pytest.raises(ValueError):
        Series("x",pd.DatetimeIndex(["2000-01-01"]*2),np.ones(2),"u","x")


def test_fingerprint_mutation():
    assert series([1,2,3]).fingerprint()==series([1,2,3]).fingerprint()
    assert series([1,2,3]).fingerprint()!=series([1,2,4]).fingerprint()


def test_window_boundaries():
    v=np.arange(80)
    w=forecast_windows(v,30,55,12,5,4)
    np.testing.assert_array_equal(w.origin,[30,34,38,42,46,50])
    for i,o in enumerate(w.origin):
        np.testing.assert_array_equal(w.x[i],v[o-12:o])
        np.testing.assert_array_equal(w.y[i],v[o:o+5])
        assert o>=30 and o+5<=55


def test_future_mutation_cannot_change_training():
    v=np.arange(100,dtype=float)
    original=forecast_windows(v,0,60,12,5,2)
    v[60:]=1e6
    changed=forecast_windows(v,0,60,12,5,2)
    np.testing.assert_array_equal(original.x,changed.x)
    np.testing.assert_array_equal(original.y,changed.y)


def test_future_value_is_never_in_origin_context():
    v=np.arange(80,dtype=float)
    before=forecast_windows(v,40,45,12,5,1)
    v[40:]=1e6
    after=forecast_windows(v,40,45,12,5,1)
    np.testing.assert_array_equal(before.x,after.x)
    assert not np.array_equal(before.y,after.y)


def test_source_windows_have_no_partition_overlap():
    cfg=replace(Config(),context=12,patch=3,horizon=3,season=12,source_stride=2,source_train_fraction=.6)
    a,b,meta=source_splits([series(np.arange(100))],cfg)
    assert a.max()<60<=b.min()
    assert set(a.flatten()).isdisjoint(set(b.flatten()))
    assert meta[0]["train_windows"]==len(a)


def test_source_future_mutation_changes_validation_only():
    cfg=replace(Config(),context=12,patch=3,horizon=3,season=12,source_stride=2,source_train_fraction=.6)
    v=np.arange(100,dtype=float)
    a,b,_=source_splits([series(v)],cfg)
    v[60:]+=10000
    c,d,_=source_splits([series(v)],cfg)
    np.testing.assert_array_equal(a,c)
    assert not np.array_equal(b,d)


def test_target_labels_disjoint():
    _,t=load_reference_data()
    (a,b,c),bounds=target_splits(t,Config())
    assert (len(a),len(b),len(c))==(577,14,14)
    assert a.origin[-1]+48<=b.origin[0]
    assert b.origin[-1]+48<=c.origin[0]
    assert all(np.diff(c.origin)==48)
    assert bounds==[(0,2688),(2688,3360),(3360,4032)]


def test_nested_reproducible_label_budget():
    w=forecast_windows(np.arange(300),0,300,24,4,2)
    a=label_subset(w,.1,17);b=label_subset(w,.25,17);c=label_subset(w,1,17)
    assert set(a.origin)<set(b.origin)<set(c.origin)
    np.testing.assert_array_equal(a.origin,label_subset(w,.1,17).origin)
    assert not np.array_equal(a.origin,label_subset(w,.1,18).origin)


@pytest.mark.parametrize("args",[(0,3,12,5,1),(-1,40,12,5,1),(0,80,12,5,0)])
def test_invalid_windows(args):
    with pytest.raises(ValueError):
        forecast_windows(np.arange(50),*args)


def test_short_source():
    with pytest.raises(ValueError):
        patch_windows(np.arange(8),12,1)
