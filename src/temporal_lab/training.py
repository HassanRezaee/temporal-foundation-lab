"""Optimization loops with fixed validation masks and best-epoch checkpoints."""
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .models import MaskedModel, PatchForecaster, LSTMForecaster, make_mask, forecast_loss, predict


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(*arrays, batch_size, shuffle=False, seed=0):
    return DataLoader(TensorDataset(*(torch.as_tensor(a) for a in arrays)),
                      batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


def optimize(model, optimizer, train, validation, loss_fn, epochs, device):
    best, best_epoch, weights, history = float("inf"), None, None, []
    start = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        total = n = 0
        for batch in train:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch, device, True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach().item() * len(batch[0])
            n += len(batch[0])
        model.eval()
        vloss = vn = 0
        with torch.no_grad():
            for batch in validation:
                vloss += loss_fn(model, batch, device, False).item() * len(batch[0])
                vn += len(batch[0])
        vloss /= vn
        if not np.isfinite(vloss):
            raise FloatingPointError("Nonfinite validation loss")
        history.append({"epoch": epoch, "train_loss": total/n, "val_loss": vloss,
                        "seconds": time.perf_counter()-start})
        if vloss < best:
            best, best_epoch, weights = vloss, epoch, snapshot(model)
    model.load_state_dict(weights)
    model.eval()
    return history, best_epoch, best, time.perf_counter()-start


def pretrain(train, val, cfg, seed, device):
    seed_everything(seed)
    model = MaskedModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain_lr, weight_decay=cfg.weight_decay)
    batches = loader(train, batch_size=cfg.batch_size, shuffle=True, seed=seed+1)
    masks = torch.Generator().manual_seed(seed+2)
    vm = make_mask(len(val), model.encoder.n_patches, cfg.mask_ratio, torch.Generator().manual_seed(919))
    validation = loader(val, vm, batch_size=cfg.batch_size)

    def loss_fn(model, batch, device, training):
        x = batch[0].to(device)
        mask = make_mask(len(x), model.encoder.n_patches, cfg.mask_ratio, masks) if training else batch[1]
        return model.loss(x, mask.to(device))

    history, epoch, loss, elapsed = optimize(model,opt,batches,validation,loss_fn,cfg.pretrain_epochs,device)
    history = [{"stage":"pretrain","model":"masked_encoder","seed":seed,"fraction":0.,**row} for row in history]
    return model, history, epoch, loss, elapsed


def fit_forecaster(mode, train, val, cfg, seed, device, encoder_state=None):
    seed_everything(seed)
    if mode == "lstm":
        model = LSTMForecaster(cfg)
    elif mode in ("scratch", "frozen", "finetune"):
        if mode != "scratch" and encoder_state is None:
            raise ValueError("A transfer model requires pretrained weights")
        model = PatchForecaster(cfg, encoder_state if mode != "scratch" else None, mode == "frozen")
    else:
        raise ValueError(f"Unknown model {mode}")
    model.to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=cfg.forecast_lr, weight_decay=cfg.weight_decay)
    batches = loader(train.x, train.y, batch_size=cfg.batch_size, shuffle=True, seed=seed+3)
    validation = loader(val.x, val.y, batch_size=cfg.batch_size)

    def loss_fn(model, batch, device, training):
        return forecast_loss(model, batch[0].to(device), batch[1].to(device))

    history, epoch, loss, elapsed = optimize(model,opt,batches,validation,loss_fn,cfg.forecast_epochs,device)
    history = [{"stage":"forecast","model":mode,"seed":seed,**row} for row in history]
    return model, history, epoch, loss, elapsed


def forecast(model, windows, batch_size, device):
    model.eval()
    outputs = []
    for (x,) in loader(windows.x, batch_size=batch_size):
        outputs.append(predict(model, x.to(device)).cpu().numpy())
    return np.concatenate(outputs)
