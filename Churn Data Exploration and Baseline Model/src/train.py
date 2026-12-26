"""Reproduce the exploration and baseline analysis from the original fictional records."""
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .pipeline import *

OUT=ROOT/"outputs"; FIG=OUT/"figures"
for p in [OUT,FIG]: p.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({"figure.dpi":140,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","font.size":10,"axes.labelcolor":"#334155","xtick.color":"#475569","ytick.color":"#475569","figure.facecolor":"white"})
COLORS=["#267D82","#E06D54"]
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG/name,bbox_inches="tight"); plt.close()
def dump(path,data):
    path.write_text(json.dumps(data,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
def fmt(x): return f"{x:.3f}"
def main():
    df=load_data()
    Xtr,Xte,ytr,yte=split(df)
    pd.DataFrame({"column":df.columns,"missing":df.isna().sum().values,"missing_pct":df.isna().mean().values*100}).to_csv(OUT/"missing_values.csv",index=False)
    pd.DataFrame({"customer_id":df.customer_id,"split":np.where(df.index.isin(Xtr.index),"train","test")}).to_csv(OUT/"split_assignments.csv",index=False)
    stats={"customers":len(df),"churned":int(df.churned.sum()),"churn_rate":df.churned.mean(),"train_size":len(Xtr),"test_size":len(Xte),"train_churned":int(ytr.sum()),"test_churned":int(yte.sum()),"duplicate_ids":int(df.customer_id.duplicated().sum()),"duplicate_rows":int(df.duplicated().sum()),"dataset_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),"seed":SEED}
    dump(OUT/"dataset_summary.json",stats)
    eda=df.groupby("churned")[NUM].agg(["mean","median","count"])
    eda.to_csv(OUT/"eda_group_summary.csv")
    for field,label,name in [("days_since_last_login","Days since last login","01_login_days.png"),("tenure_months","Tenure (months)","02_tenure.png"),("books_read_last_30d","Books read in last 30 days","03_reading.png")]:
        fig,ax=plt.subplots(figsize=(7,3.6))
        b=ax.boxplot([df.loc[df.churned==i,field].dropna() for i in [0,1]],patch_artist=True,tick_labels=["Stayed","Churned"],widths=.45,showfliers=True,medianprops={"color":"#fff","linewidth":2})
        for patch,c in zip(b["boxes"],COLORS): patch.set_facecolor(c); patch.set_edgecolor(c)
        ax.set(title=label+" by customer outcome",ylabel=label);ax.grid(axis="y",alpha=.14)
        savefig(name)
    rates=df.groupby("plan").churned.agg(["mean","count"]).sort_values("mean")
    fig,ax=plt.subplots(figsize=(7,3.6));ax.bar(rates.index,rates["mean"]*100,color=COLORS[0]);ax.set(ylabel="Observed churn (%)",title="Churn rate by plan");ax.bar_label(ax.containers[0],fmt="%.1f%%",padding=3);ax.set_ylim(0, max(rates["mean"]*100)*1.20);savefig("04_churn_by_plan.png")
    dummy,logistic=fit_baseline(Xtr,ytr)
    base=pd.DataFrame([{"model":"Always not churned",**score(dummy,Xte,yte)},{"model":"Logistic Regression",**score(logistic,Xte,yte)}])
    base.to_csv(OUT/"baseline_metrics.csv",index=False)
    def matrix_chart(models,name):
        fig,axs=plt.subplots(1,len(models),figsize=(5*len(models),4),squeeze=False)
        for ax,(label,m) in zip(axs[0],models):
            cm=confusion_matrix(yte,m.predict(Xte),labels=[0,1])
            ax.imshow(cm,cmap="GnBu",vmin=0,vmax=cm.max())
            for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center",fontweight="bold",color="white" if v>cm.max()*.55 else "#172554",fontsize=17)
            ax.set(xticks=[0,1],xticklabels=["Stay","Churn"],yticks=[0,1],yticklabels=["Stay","Churn"],xlabel="Predicted",ylabel="Actual",title=label)
        savefig(name)
    matrix_chart([("Baseline",dummy),("Logistic regression",logistic)],"05_baseline_confusion.png")
    print("BASELINE\n",base.to_string(index=False),flush=True)

if __name__=="__main__":
    main()
