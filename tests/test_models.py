from dataclasses import replace
import numpy as np
import pytest
import torch
from temporal_lab.config import Config
from temporal_lab.models import (make_mask, context_scale, MaskedModel, PatchForecaster,
                                 LSTMForecaster, ordered_quantiles, pinball, predict, forecast_loss)
from temporal_lab.training import seed_everything, snapshot, count_parameters, fit_forecaster, pretrain
from temporal_lab.data import forecast_windows


@pytest.fixture
def cfg():
    torch.set_num_threads(1)
    return replace(Config(),context=24,horizon=6,season=24,patch=4,width=16,heads=2,layers=1,
                   batch_size=8,pretrain_epochs=2,forecast_epochs=2)


def test_mask_exact_count_and_determinism():
    a=make_mask(10,6,.4,torch.Generator().manual_seed(99))
    b=make_mask(10,6,.4,torch.Generator().manual_seed(99))
    assert torch.equal(a,b) and a.dtype==torch.bool
    assert torch.all(a.sum(1)==2)


@pytest.mark.parametrize("ratio",[.001,.999])
def test_mask_keeps_visible_and_hidden(ratio):
    a=make_mask(5,6,ratio,torch.Generator().manual_seed(1))
    assert torch.all((a.sum(1)>0)&(a.sum(1)<6))


def test_context_scaling():
    x=torch.tensor([[1.,2.,3.,4.]])
    z,mu,sd=context_scale(x)
    torch.testing.assert_close(z.mean(1),torch.zeros(1))
    torch.testing.assert_close((z**2).mean(1),torch.ones(1))
    torch.testing.assert_close(z*sd+mu,x)


def test_constant_context_finite():
    z,_,sd=context_scale(torch.ones(3,4))
    assert torch.isfinite(z).all() and torch.all(sd>0)
    assert torch.all(z==0)


def test_hidden_values_cannot_leak_into_encoder(cfg):
    seed_everything(10)
    model=MaskedModel(cfg).eval()
    x=torch.randn(2,cfg.context)
    mask=make_mask(2,cfg.context//cfg.patch,.5,torch.Generator().manual_seed(11))
    hidden=mask.repeat_interleave(cfg.patch,1)
    changed=x.clone();changed[hidden]+=100000
    with torch.no_grad():
        a,_,mu,sd=model(x,mask)
        b,_,mu2,sd2=model(changed,mask)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=0)
    torch.testing.assert_close(mu,mu2,atol=0,rtol=0)
    torch.testing.assert_close(sd,sd2,atol=0,rtol=0)


def test_pretraining_has_finite_gradients(cfg):
    model=MaskedModel(cfg)
    x=torch.randn(4,cfg.context)
    mask=make_mask(4,cfg.context//cfg.patch,.4,torch.Generator().manual_seed(9))
    loss=model.loss(x,mask);loss.backward()
    assert loss.item()>=0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_ordered_quantiles():
    q=ordered_quantiles(torch.randn(4,6,3)*10)
    assert torch.all(q[...,0]<=q[...,1]) and torch.all(q[...,1]<=q[...,2])


def test_pinball_known_value():
    q=torch.tensor([[[0.,1.,2.]]]);y=torch.tensor([[1.]])
    assert pinball(q,y).item()==pytest.approx(.2/3)


@pytest.mark.parametrize("kind",["patch","lstm"])
def test_forecast_shape_and_units(cfg,kind):
    model=(PatchForecaster(cfg) if kind=="patch" else LSTMForecaster(cfg)).eval()
    x=torch.randn(4,cfg.context)*5+100
    q=predict(model,x)
    assert q.shape==(4,cfg.horizon,3)
    assert torch.all(q[...,0]<=q[...,1]) and torch.all(q[...,1]<=q[...,2])
    torch.testing.assert_close(predict(model,x+500),q+500,rtol=0,atol=.0002)
    assert torch.isfinite(forecast_loss(model,x,torch.randn(4,cfg.horizon)*5+100))


def test_frozen_encoder_not_updated(cfg):
    enc=MaskedModel(cfg).encoder
    initial=snapshot(enc)
    model=PatchForecaster(cfg,initial,freeze=True)
    model.train()
    assert not model.encoder.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    _,n=count_parameters(model)
    assert n==sum(p.numel() for p in model.head.parameters())
    opt=torch.optim.AdamW(model.head.parameters())
    opt.zero_grad();forecast_loss(model,torch.randn(3,24),torch.randn(3,6)).backward();opt.step()
    for key,val in model.encoder.state_dict().items():torch.testing.assert_close(val,initial[key],rtol=0,atol=0)


def test_finetune_encoder_has_gradients(cfg):
    model=PatchForecaster(cfg,snapshot(MaskedModel(cfg).encoder),freeze=False)
    forecast_loss(model,torch.randn(2,24),torch.randn(2,6)).backward()
    assert model.encoder.embed.weight.grad is not None
    assert model.encoder.embed.weight.grad.abs().sum()>0


def test_forecast_training_modes(cfg):
    w=forecast_windows(np.sin(np.arange(150)/5).astype(np.float32),0,100,24,6,4)
    v=forecast_windows(np.sin(np.arange(150)/5).astype(np.float32),100,150,24,6,6)
    enc=snapshot(MaskedModel(cfg).encoder)
    for mode in ["scratch","frozen","finetune","lstm"]:
        m,h,best,loss,elapsed=fit_forecaster(mode,w,v,cfg,17,"cpu",enc)
        assert len(h)==2 and best in (1,2) and np.isfinite(loss)
        assert m.training is False
    with pytest.raises(ValueError):fit_forecaster("frozen",w,v,cfg,17,"cpu")
    with pytest.raises(ValueError):fit_forecaster("other",w,v,cfg,17,"cpu")


def test_pretraining_reproducibility(cfg):
    rng=np.random.default_rng(9)
    x=rng.normal(size=(16,24)).astype(np.float32);v=rng.normal(size=(8,24)).astype(np.float32)
    _,a,_,l,_=pretrain(x,v,cfg,17,"cpu")
    _,b,_,m,_=pretrain(x,v,cfg,17,"cpu")
    np.testing.assert_allclose([row["val_loss"] for row in a],[row["val_loss"] for row in b],rtol=0,atol=0)
    assert l==m
