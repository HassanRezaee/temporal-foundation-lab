"""Render figures from saved measurements, not from a simulated result table."""
from pathlib import Path
import json
import html
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

NAMES = {"scratch":"Scratch transformer", "frozen":"Frozen encoder", "finetune":"Full fine-tune",
         "lstm":"LSTM", "persistence":"Persistence", "daily_naive":"Daily naive",
         "seasonal_naive":"Weekly naive", "ridge":"Ridge"}
NEURAL = ["scratch","frozen","finetune","lstm"]
COLORS = {"scratch":"#82909F", "frozen":"#B28A50", "finetune":"#146E78", "lstm":"#5679AA",
          "ridge":"#A05D57", "seasonal_naive":"#344454", "daily_naive":"#9D7FAD", "persistence":"#B6BBC1"}


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":12,
                         "axes.titleweight":"semibold", "axes.labelsize":10, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.edgecolor":"#AAB4BE", "axes.grid":True,
                         "grid.alpha":.16, "grid.color":"#748393", "figure.facecolor":"white",
                         "axes.facecolor":"white", "legend.frameon":False, "svg.fonttype":"none",
                         "savefig.dpi":160, "text.color":"#253849", "axes.labelcolor":"#253849",
                         "xtick.color":"#506474", "ytick.color":"#506474"})


def save(fig, out, name):
    fig.savefig(out/f"{name}.png",bbox_inches="tight",pad_inches=.16)
    fig.savefig(out/f"{name}.svg",bbox_inches="tight",pad_inches=.16)
    plt.close(fig)


def bands(ax, frame, value, color, label, linestyle="-"):
    a = frame.groupby("epoch")[value].agg(["mean","std"]).reset_index()
    xs = a.epoch.to_numpy()
    mu, sd = a["mean"].to_numpy(), a["std"].fillna(0).to_numpy()
    ax.plot(xs,mu,color=color,label=label,linestyle=linestyle,lw=2)
    if frame.seed.nunique()>1:
        ax.fill_between(xs,mu-sd,mu+sd,color=color,alpha=.12,linewidth=0)


def render(run_dir: Path):
    style()
    r = Path(run_dir)
    manifest=json.loads((r/"manifest.json").read_text())
    cfg=json.loads((r/"config.json").read_text())
    if "completed_fits" not in manifest:
        raise ValueError("Incomplete run; do not generate a final report")
    h=pd.read_csv(r/"history.csv")
    a=pd.read_csv(r/"aggregate.csv")
    p=pd.read_csv(r/"predictions.csv",parse_dates=["origin","date"])
    from .data import load_reference_data
    _,target=load_reference_data()
    if target.fingerprint()!=manifest["target_sha256"]:
        raise ValueError("The packaged dataset differs from the reference fingerprint")
    data=pd.DataFrame({"date":target.dates,"demand_mw":target.values})
    recon=pd.read_csv(r/"source_reconstruction.csv")
    f=r/"figures"; f.mkdir(exist_ok=True)
    seeds=cfg["seeds"]; fractions=sorted(cfg["label_fractions"])
    seed=seeds[0]; largest=max(fractions)
    # 1. All target observations and immutable evaluation boundaries.
    fig,ax=plt.subplots(figsize=(10,3.2))
    ax.plot(data.date,data.demand_mw/1000,color="#284F67",lw=.8)
    for i,s in enumerate(manifest["splits"]):
        lo=pd.Timestamp(s["start"]); hi=pd.Timestamp(s["end_inclusive"])
        ax.axvspan(lo,hi,color=["#DDEBE8","#F0E3C5","#E4E9F3"][i],alpha=.65,zorder=0)
        ax.text(lo+(hi-lo)/2, .95, s["name"].upper(),transform=ax.get_xaxis_transform(),
                ha="center",va="top",fontweight="bold",fontsize=9)
    ax.set(title="Real electricity demand and chronological holdout",ylabel="Demand (GW)",xlabel="England and Wales · 2000")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    save(fig,f,"01_target_split")
    # 2. Actual train and validation masked reconstruction curves; seed variation.
    hp=h[h.stage.eq("pretrain")]
    baseline=recon[recon.model.eq("visible_mean")]
    mean_mse=np.average(baseline.masked_mse,weights=baseline.windows)
    interp=recon[recon.model.eq("linear_interpolation")]
    interp_mse=np.average(interp.masked_mse,weights=interp.windows)
    fig,ax=plt.subplots(figsize=(9.4,4.0))
    bands(ax,hp,"train_loss","#5679AA","Training (fresh masks)")
    bands(ax,hp,"val_loss","#146E78","Validation (fixed masks)")
    ax.axhline(mean_mse,color="#344454",ls="--",lw=1.3,label="Visible-mean baseline (validation)")
    ax.axhline(interp_mse,color="#B28A50",ls=":",lw=1.6,label="Linear interpolation (validation)")
    ax.set(title="Stage 1 · masked-patch pretraining",xlabel="Epoch",ylabel="Masked normalized MSE")
    ax.legend(loc="best",fontsize=9)
    save(fig,f,"02_pretraining_loss")
    # 3. First CO2 source validation window: mask locations and model reconstruction.
    ex=pd.read_csv(r/"masked_example.csv")
    mask=ex.masked.astype(str).str.lower().eq("true").to_numpy()
    xx=ex.step.to_numpy(); yy=ex.actual.to_numpy(); pp=ex.prediction.to_numpy()
    fig,ax=plt.subplots(figsize=(10,3.5))
    ax.plot(xx,yy,color="#A0A9B0",lw=1.1,label="Ground truth (hidden and observed)")
    ax.plot(xx,np.where(~mask,yy,np.nan),color="#284F67",lw=1.9,label="Visible input")
    ax.plot(xx,np.where(mask,pp,np.nan),color="#C0753E",lw=1.8,label="Reconstructed hidden values")
    for start in range(0,len(xx),cfg["patch"]):
        if mask[start]: ax.axvspan(start-.5,min(start+cfg["patch"]-.5,len(xx)-.5),color="#E6BD7E",alpha=.2,lw=0)
    ax.set(title="Masked reconstruction · Mauna Loa CO₂ validation window",xlabel="Weekly sample index",ylabel="CO₂ (ppm)")
    ax.legend(loc="best",fontsize=8,ncol=1)
    save(fig,f,"03_masked_reconstruction")
    # 4. Training and validation losses by budget and transfer mode.
    fig,axes=plt.subplots(2,len(fractions),figsize=(4.1*len(fractions),6.0),squeeze=False,sharex=True)
    hf=h[h.stage.eq("forecast")]
    for j,frac in enumerate(fractions):
        for i,field in enumerate(["train_loss","val_loss"]):
            ax=axes[i,j]
            for name in NEURAL:
                b=hf[(hf.model==name)&(hf.fraction==frac)]
                bands(ax,b,field,COLORS[name],NAMES[name])
            ax.set_title(f"{frac:.0%} labels · {'train' if i==0 else 'validation'}")
            if j==0: ax.set_ylabel("Normalized pinball loss")
            if i==1: ax.set_xlabel("Epoch")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,fontsize=9,bbox_to_anchor=(.5,-.005))
    fig.suptitle("Stage 2 · transfer learning vs training from scratch",fontsize=14,fontweight="semibold")
    fig.tight_layout(rect=(0,.06,1,.94))
    save(fig,f,"04_finetuning_loss")
    # 5. Sample efficiency. Avoid implying a result for unsupported fractions.
    fig,ax=plt.subplots(figsize=(9.6,4.2))
    for name in [*NEURAL,"ridge","seasonal_naive"]:
        t=a[a.model.eq(name)].sort_values("fraction")
        ax.errorbar(t.fraction*100,t.mae_mean,yerr=t.mae_std.fillna(0),marker="o",capsize=3,lw=1.8,
                    color=COLORS[name],label=NAMES[name],linestyle="--" if name=="seasonal_naive" else "-")
    ax.set(title="Held-out accuracy vs labeled-window budget",xlabel="Available training windows (%)",ylabel="Mean absolute error (MW)",xticks=[x*100 for x in fractions])
    ax.legend(ncol=2,fontsize=8)
    save(fig,f,"05_sample_efficiency")
    # 6. First four test origins, fixed seed 17, largest label budget. No cherry-picking.
    sub=p[(p.seed==seed)&(p.fraction==largest)]
    origins=sorted(sub.origin.unique())[:min(4,sub.origin.nunique())]
    fig,axes=plt.subplots(len(origins),1,figsize=(10,2.05*len(origins)),squeeze=False,sharex=False)
    for ax,origin in zip(axes[:,0],origins):
        t=sub[sub.origin.eq(origin)]
        full=t[t.model.eq("finetune")].sort_values("horizon")
        naive=t[t.model.eq("seasonal_naive")].sort_values("horizon")
        ax.fill_between(full.horizon,full.q10/1000,full.q90/1000,color=COLORS["finetune"],alpha=.2,label="Predicted 80% interval")
        ax.plot(full.horizon,full.q50/1000,color=COLORS["finetune"],lw=1.8,label="Fine-tuned median")
        ax.plot(full.horizon,naive.q50/1000,color="#8C6E4E",lw=1.2,ls="--",label="Weekly naive")
        ax.plot(full.horizon,full.actual/1000,color="#263746",lw=1.3,label="Observed")
        ax.set_title(pd.Timestamp(origin).strftime("%A, %d %B %Y"),loc="left",fontsize=10)
        ax.set_ylabel("GW")
    axes[-1,0].set_xlabel("Half-hour forecast step")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,fontsize=8,bbox_to_anchor=(.5,-.005))
    fig.suptitle(f"Forecasts on the first four unseen test days · seed {seed}",fontsize=13,fontweight="semibold")
    fig.tight_layout(rect=(0,.06,1,.95))
    save(fig,f,"06_heldout_forecasts")
    # 7. Accuracy/coverage tradeoff, full budget. Width and coverage must be viewed together.
    all_models=a[a.fraction.eq(largest)].copy()
    show=all_models[all_models.model.isin([*NEURAL,"ridge","seasonal_naive"])]
    fig,ax=plt.subplots(figsize=(8.4,4.3))
    for _,m in show.iterrows():
        ax.scatter(m.interval_width_mean/1000,m.coverage_80_mean*100,s=70,color=COLORS[m.model],label=NAMES[m.model])
    ax.axhline(80,color="#344454",ls="--",lw=1.1,label="Nominal 80%")
    ax.set(title="Empirical prediction-interval coverage and width",xlabel="Mean interval width (GW; narrower is sharper)",ylabel="Observed coverage (%)")
    ax.legend(fontsize=8,ncol=2,loc="best")
    save(fig,f,"07_coverage_width")
    # Report includes real figure files and raw result table; self-contained HTML.
    names={"01_target_split":"Data and chronology","02_pretraining_loss":"Pretraining curves",
           "03_masked_reconstruction":"Reconstruction example","04_finetuning_loss":"Downstream optimization",
           "05_sample_efficiency":"Label efficiency","06_heldout_forecasts":"Held-out forecast examples",
           "07_coverage_width":"Uncertainty calibration"}
    images=[]
    for key,title in names.items():
        encoded=base64.b64encode((f/(key+".png")).read_bytes()).decode()
        images.append(f'<section><h2>{html.escape(title)}</h2><img alt="{html.escape(title)}" src="data:image/png;base64,{encoded}"></section>')
    table=a[["fraction","model","mae_mean","mae_std","rmse_mean","mase_mean","pinball_mean","coverage_80_mean","interval_width_mean"]].copy()
    table.model=table.model.map(NAMES); table.fraction=table.fraction.map(lambda x:f"{x:.0%}")
    table.coverage_80_mean*=100
    table.columns=["Labels","Model","MAE (MW)","Seed SD","RMSE (MW)","MASE","Pinball (MW)","Coverage (%)","Width (MW)"]
    table=table.sort_values(["Labels","MAE (MW)"])
    html_body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Temporal Foundation Lab — reference results</title><style>body{{font:15px/1.6 system-ui,sans-serif;max-width:1140px;padding:30px;margin:auto;color:#253849;background:#f7f9fa}}h1{{font-size:34px}}h2{{margin-top:0;font-size:21px}}section{{background:white;padding:22px;margin:20px 0;border:1px solid #dbe2e7;border-radius:7px}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;text-align:right;border-bottom:1px solid #dbe2e7}}th:nth-child(2),td:nth-child(2){{text-align:left}}th{{background:#eef3f5}}.scroll{{overflow-x:auto}}small{{color:#546675}}</style><h1>Temporal Foundation Lab</h1><p>Masked time-series pretraining and day-ahead electricity forecasting. Real archival measurements; source-only pretraining. {manifest['source_observations']:,} source values, {manifest['target_observations']:,} target values, {len(seeds)} training seeds.</p><p>Evaluation uses {manifest['splits'][2]['windows']} non-overlapping test days. Bands show seed standard deviations, not confidence intervals. The pretrained encoder is small and the reference results do not establish broad foundation-model generalization.</p>{''.join(images)}<section><h2>All test metrics</h2><div class="scroll">{table.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')}</div><p><small>Models were selected using validation loss only. Classical intervals use empirical validation residuals; neural quantiles are trained directly. No nominal coverage guarantee. Persistence and daily naive are included in the full table.</small></p></section></html>'''
    (r/"report.html").write_text(html_body)
