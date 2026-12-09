"""Paired source-only transfer experiment; retain evidence before rendering."""
from pathlib import Path
from importlib.metadata import version
import json
import platform
import time
import numpy as np
import pandas as pd
import torch
from .data import load_reference_data, source_splits, target_splits, label_subset
from .models import make_mask, context_scale
from .training import pretrain, fit_forecaster, forecast, snapshot, count_parameters
from .baselines import calibrated_baseline
from .metrics import forecast_metrics, mase_denominator, circular_block_interval

NEURAL = ("scratch", "frozen", "finetune", "lstm")
BASELINES = ("persistence", "daily_naive", "seasonal_naive", "ridge")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(cfg, out: Path, device="cpu"):
    out.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)
    sources, target = load_reference_data()
    source_train, source_val, source_meta = source_splits(sources, cfg)
    (train, val, test), bounds = target_splits(target, cfg)
    scale = mase_denominator(target.values[:bounds[0][1]], cfg.season)
    config = cfg.to_dict()
    write_json(out/"config.json", config)
    manifest = {"dataset": target.name, "target_unit": target.unit, "target_source": target.source,
                "target_sha256": target.fingerprint(), "target_observations": len(target.values),
                "source_series": source_meta, "source_windows_train": len(source_train),
                "source_windows_val": len(source_val), "source_observations": sum(len(s.values) for s in sources),
                "splits": [{"name": n, "start": str(target.dates[a]), "end_inclusive": str(target.dates[b-1]),
                            "index_start": a, "index_end_exclusive": b, "windows": len(w)}
                           for n, (a,b), w in zip(("train", "validation", "test"), bounds, (train,val,test))],
                "mase_scale": scale, "pretraining_target_overlap": False,
                "device": str(device), "python": platform.python_version(),
                "platform": platform.platform(), "versions": {k:version(k) for k in
                ("torch", "numpy", "pandas", "pmdarima", "statsmodels", "scikit-learn", "matplotlib")}}
    write_json(out/"manifest.json", manifest)
    history, metrics, predictions, pre_metrics = [], [], [], []
    source_eval = []
    fixed_masks = make_mask(len(source_val), cfg.context//cfg.patch, cfg.mask_ratio,
                            torch.Generator().manual_seed(919))
    hidden = fixed_masks.repeat_interleave(cfg.patch, dim=1)
    normalized, _, _ = context_scale(torch.as_tensor(source_val), ~hidden)
    z, masked = normalized.numpy(), hidden.numpy()
    # Per-window normalized MSE, same fixed masked locations for all models.
    mean_errors = np.array([np.mean(row[m]**2) for row,m in zip(z,masked)])
    interp_errors = np.array([np.mean((np.interp(np.flatnonzero(m),np.flatnonzero(~m),row[~m])-row[m])**2)
                              for row,m in zip(z,masked)])
    offsets = np.cumsum([0]+[r["val_windows"] for r in source_meta])
    for i,row in enumerate(source_meta):
        sl = slice(offsets[i],offsets[i+1])
        for name,errors in [("visible_mean",mean_errors),("linear_interpolation",interp_errors)]:
            source_eval.append({"series":row["series"],"model":name,"seed":-1,
                                "windows":row["val_windows"],"masked_mse":float(errors[sl].mean())})
    for seed in cfg.seeds:
        pretrained, ph, epoch, loss, elapsed = pretrain(source_train, source_val, cfg, seed, device)
        history.extend(ph)
        params, _ = count_parameters(pretrained.encoder)
        pre_metrics.append({"seed": seed, "best_epoch": epoch, "val_masked_mse": loss,
                            "encoder_parameters": params, "seconds": elapsed})
        encoder_state = snapshot(pretrained.encoder)
        errors = []
        with torch.no_grad():
            for start in range(0,len(source_val),cfg.batch_size):
                sl = slice(start,start+cfg.batch_size)
                pred, truth, _, _ = pretrained(torch.as_tensor(source_val[sl]).to(device),fixed_masks[sl].to(device))
                diff = (pred-truth).square().cpu().numpy()
                errors.extend([float(e[m].mean()) for e,m in zip(diff,masked[sl])])
        errors = np.array(errors)
        for i,row in enumerate(source_meta):
            source_eval.append({"series":row["series"],"model":"masked_encoder","seed":seed,
                                "windows":row["val_windows"],"masked_mse":float(errors[offsets[i]:offsets[i+1]].mean())})
        if seed == cfg.seeds[0]:
            torch.save({"config": config, "encoder": encoder_state, "model":snapshot(pretrained)}, out/"pretrained_encoder.pt")
            # First CO2 validation window, specified in advance for a smooth physical-series illustration.
            example_index = int(offsets[next(i for i,r in enumerate(source_meta) if r["series"]=="Mauna Loa CO2")])
            x = torch.as_tensor(source_val[example_index:example_index+1]).to(device)
            mask = fixed_masks[example_index:example_index+1].to(device)
            with torch.no_grad():
                pred, normalized, mu, sd = pretrained(x, mask)
                rec = (pred*sd+mu).cpu().numpy()[0]
            pd.DataFrame({"step": np.arange(cfg.context), "actual": x.cpu().numpy()[0],
                          "series":"Mauna Loa CO2", "masked": mask.repeat_interleave(cfg.patch,1).cpu().numpy()[0],
                          "prediction": rec}).to_csv(out/"masked_example.csv", index=False)
        print(f"pretrain seed={seed}: val masked MSE {loss:.4f} (epoch {epoch}); {elapsed:.1f}s", flush=True)
        for fraction in cfg.label_fractions:
            subset = label_subset(train, fraction, seed)
            for name in (*NEURAL, *BASELINES):
                started = time.perf_counter()
                if name in NEURAL:
                    model, h, best_epoch, best_loss, seconds = fit_forecaster(
                        name, subset, val, cfg, seed, device, encoder_state)
                    history.extend([{**row,"fraction":fraction} for row in h])
                    q = forecast(model, test, cfg.batch_size, device)
                    nparam, trainparam = count_parameters(model)
                    if seed == cfg.seeds[0] and fraction == max(cfg.label_fractions) and name == "finetune":
                        torch.save({"config":config,"model":snapshot(model)}, out/"finetuned_forecaster.pt")
                else:
                    q = calibrated_baseline(name, subset, val, test, cfg)
                    best_epoch, best_loss, nparam, trainparam = None, None, None, None
                    seconds = time.perf_counter()-started
                m = forecast_metrics(test.y, q, scale)
                metrics.append({"model": name, "seed": seed, "fraction": fraction,
                                "train_windows": len(subset), "test_origins":len(test),
                                "best_epoch":best_epoch,"best_val_loss":best_loss,
                                "parameters":nparam,"trainable_parameters":trainparam,
                                "train_seconds":seconds, **m})
                for i, origin in enumerate(test.origin):
                    for hidx in range(cfg.horizon):
                        predictions.append({"model":name,"seed":seed,"fraction":fraction,
                                            "origin":str(target.dates[origin]),"horizon":hidx+1,
                                            "date":str(target.dates[origin+hidx]),"actual":float(test.y[i,hidx]),
                                            "q10":float(q[i,hidx,0]),"q50":float(q[i,hidx,1]),"q90":float(q[i,hidx,2])})
                print(f"{name:14s} seed={seed} labels={fraction:.0%}: MAE {m['mae']:.1f} MW, {seconds:.1f}s", flush=True)
        pd.DataFrame(history).to_csv(out/"history.csv", index=False)
        pd.DataFrame(metrics).to_csv(out/"metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(out/"predictions.csv", index=False)
        pd.DataFrame(pre_metrics).to_csv(out/"pretraining.csv", index=False)
        pd.DataFrame(source_eval).to_csv(out/"source_reconstruction.csv",index=False)
    mf = pd.DataFrame(metrics)
    fields = ["mae","rmse","mase","pinball","coverage_80","interval_width","train_seconds"]
    agg = mf.groupby(["fraction","model"],sort=True)[fields].agg(["mean","std"]).reset_index()
    agg.columns = ["_".join(x).rstrip("_") for x in agg.columns]
    agg.to_csv(out/"aggregate.csv",index=False)
    boot = []
    p = pd.DataFrame(predictions)
    if cfg.eval_stride >= cfg.horizon:
        for f in cfg.label_fractions:
            t = p.loc[p.fraction.eq(f)]
            piv = t.pivot(index=["seed","origin","horizon"],columns="model",values="q50")
            truth = t.drop_duplicates(["seed","origin","horizon"]).set_index(["seed","origin","horizon"]).actual.reindex(piv.index)
            for a,b in [("finetune","scratch"),("finetune","seasonal_naive")]:
                daydiff = ((piv[a]-truth).abs()-(piv[b]-truth).abs()).groupby(level="origin").mean().to_numpy()
                boot.append({"fraction":f,"a":a,"b":b,**circular_block_interval(daydiff,block=min(3,len(daydiff)))})
    pd.DataFrame(boot, columns=["fraction","a","b","difference_mae","lo","hi","block_origins","origins","replicates"]).to_csv(out/"paired_bootstrap.csv",index=False)
    manifest["elapsed_seconds"] = time.perf_counter()-start_time
    manifest["completed_fits"] = len(metrics)
    manifest["neural_fits"] = len(cfg.seeds)*len(cfg.label_fractions)*len(NEURAL)
    manifest["prediction_rows"] = len(predictions)
    write_json(out/"manifest.json", manifest)
    return manifest
