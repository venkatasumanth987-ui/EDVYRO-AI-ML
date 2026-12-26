"""Run every analysis from the supplied fictional records, write reproducible outputs."""
import json
import hashlib
import platform
import joblib
import sklearn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay
from .pipeline import *

OUT=ROOT/"outputs"; FIG=OUT/"figures"; ART=ROOT/"artifacts"
for p in [OUT,FIG,ART]: p.mkdir(exist_ok=True,parents=True)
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
    searches,winner=tune(Xtr,ytr)
    grid_records=[]; comparison=[]
    for name,s in searches.items():
        r=pd.DataFrame(s.cv_results_)
        for _,v in r.iterrows():
            grid_records.append({"model":name,"parameters":json.dumps(v.params,sort_keys=True),"mean_cv_f1":v.mean_test_f1,"std_cv_f1":v.std_test_f1,
                "mean_cv_precision":v.mean_test_precision,"std_cv_precision":v.std_test_precision,"mean_cv_recall":v.mean_test_recall,"std_cv_recall":v.std_test_recall,"mean_cv_roc_auc":v.mean_test_roc_auc,"std_cv_roc_auc":v.std_test_roc_auc,"mean_cv_accuracy":v.mean_test_accuracy,"std_cv_accuracy":v.std_test_accuracy,"rank_cv_f1":int(v.rank_test_f1)})
        comparison.append({"model":name,"best_parameters":json.dumps(s.best_params_,sort_keys=True),**{f"{stat}_cv_{m}":float(s.cv_results_[f"{stat}_test_{m}"][s.best_index_]) for m in ["precision","recall","f1","roc_auc","accuracy"] for stat in ["mean","std"]}})
    comp=pd.DataFrame(comparison); comp.to_csv(OUT/"model_comparison.csv",index=False)
    pd.DataFrame(grid_records).to_csv(OUT/"grid_search_results.csv",index=False)
    model=searches[winner].best_estimator_
    pd.DataFrame([{"model":winner,**score(model,Xte,yte)}]).to_csv(OUT/"selected_test_metrics.csv",index=False)
    joblib.dump(model,ART/"churn_pipeline.joblib",compress=3)
    ref=reference(Xtr);dump(ART/"reference.json",ref)
    dump(ART/"metadata.json",{"model":winner,"selection_metric":"mean 5-fold training CV F1","threshold":0.5,"best_parameters":searches[winner].best_params_,"python":platform.python_version(),"scikit_learn":sklearn.__version__,"training_rows":len(Xtr),"test_rows":len(Xte),"data_source":"EdVyro fictional PageLeaf practice data","metrics":score(model,Xte,yte)})
    print("COMPARISON\n",comp.to_string(index=False),"\nWINNER",winner,flush=True)
    fig,ax=plt.subplots(figsize=(8,4))
    metrics=["precision","recall","f1","roc_auc"]; x=np.arange(len(comp)); width=.19
    for i,k in enumerate(metrics):ax.bar(x+(i-1.5)*width,comp["mean_cv_"+k],width,yerr=comp["std_cv_"+k],capsize=3,label=k.upper(),color=["#267D82","#E06D54","#6158A7","#C3A354"][i])
    ax.set(xticks=x,xticklabels=comp.model,ylim=(0,1.05),ylabel="Mean 5-fold training CV score (± SD)",title="Tuned model comparison");ax.legend(ncol=4,loc="upper center");ax.grid(axis="y",alpha=.12);savefig("06_model_comparison.png")
    fig,ax=plt.subplots(figsize=(6,4))
    RocCurveDisplay.from_estimator(model,Xte,yte,name=winner,ax=ax)
    ax.plot([0,1],[0,1],"--",color="#94a3b8");ax.set_title("Selected model: test ROC curve");savefig("07_roc_curves.png")
    matrix_chart([(winner,model)],"08_selected_confusion.png")
    importance=permutation_importance(model,Xte,yte,scoring="roc_auc",n_repeats=20,random_state=SEED,n_jobs=2)
    imp=pd.DataFrame({"feature":FEATURES,"label":[LABELS[f] for f in FEATURES],"mean_auc_drop":importance.importances_mean,"std_auc_drop":importance.importances_std}).sort_values("mean_auc_drop",ascending=False)
    imp.to_csv(OUT/"feature_importance.csv",index=False)
    print("IMPORTANCE\n",imp.head(5).to_string(index=False),flush=True)
    q=imp.sort_values("mean_auc_drop");fig,ax=plt.subplots(figsize=(8,5));ax.barh(q.label,q.mean_auc_drop,xerr=q.std_auc_drop,color="#267D82",alpha=.9);ax.axvline(0,color="#64748b",lw=1);ax.set(xlabel="Mean ROC-AUC decrease (20 permutations; ± SD)",title="Global permutation importance (holdout)");savefig("09_feature_importance.png")
    probs=model.predict_proba(Xte)[:,1];pred=model.predict(Xte)
    order=np.argsort(probs); example_ids=[order[0],int(np.argmin(np.abs(probs-.5))),order[-1]]
    local=[]
    for pos,label,action in zip(example_ids,["Low score","Borderline score","High score"],["Continue normal service; offer reading recommendations without unnecessary outreach.","Offer a short, voluntary check-in to understand satisfaction or engagement before deciding on outreach.","Prioritize a human-reviewed support check-in; ask about reading barriers and service issues."]):
        row=Xte.iloc[[pos]]; effects=explanations(model,row,ref)
        record={"case":label,"customer_id":str(df.loc[row.index[0],"customer_id"]),"actual_churn":int(yte.iloc[pos]),"risk":float(probs[pos]),"prediction":int(pred[pos]),"action":action,"features":{k:(None if pd.isna(v) else v) for k,v in row.iloc[0].items()},"effects":effects}
        local.append(record)
    dump(OUT/"customer_explanations.json",local)
    contexts=[]
    for feature,left_label,left,right_label,right in [("app_rating","Rating 1–3",df.app_rating<=3,"Rating 4–5",df.app_rating>=4),("books_read_last_30d","0–2 books",df.books_read_last_30d<=2,"3+ books",df.books_read_last_30d>=3),("autopay","Autopay no",df.autopay=="no","Autopay yes",df.autopay=="yes"),("tenure_months","1–6 months",df.tenure_months<=6,"7+ months",df.tenure_months>6),("days_since_last_login","10+ days",df.days_since_last_login>=10,"0–9 days",df.days_since_last_login<10)]:
        contexts.append(dict(feature=feature,group_a=left_label,n_a=int(left.sum()),churn_rate_a=df.loc[left,"churned"].mean(),group_b=right_label,n_b=int(right.sum()),churn_rate_b=df.loc[right,"churned"].mean()))
    pd.DataFrame(contexts).to_csv(OUT/"feature_behavior_context.csv",index=False)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,ex in zip(axs,local):
        reasons=ex["effects"][:3][::-1]; vals=[r["delta"]*100 for r in reasons]
        ax.barh([r["label"] for r in reasons],vals,color=[COLORS[1] if v>0 else COLORS[0] for v in vals]);ax.axvline(0,color="#64748b",lw=1);ax.set_title(f'{ex["customer_id"]}: {ex["risk"]:.1%} risk');ax.set_xlabel("Score difference (pp)")
    savefig("10_local_explanations.png")
    fair=fairness(Xte,yte,pred);fair.to_csv(OUT/"fairness_by_group.csv",index=False)
    print("FAIRNESS\n",fair.to_string(index=False),flush=True)
    fig,ax=plt.subplots(figsize=(9,4));g=np.arange(len(fair));ax.bar(g-.18,fair.recall,.36,label="Recall",color=COLORS[0]);ax.bar(g+.18,fair.false_positive_rate,.36,label="False-positive rate",color=COLORS[1]);ax.set(xticks=g,xticklabels=[f"{r.group}\n(n={r.n})" for r in fair.itertuples()],ylim=(0,1.05),ylabel="Rate",title="Error rates across regions and subscription plans");ax.legend();savefig("11_fairness.png")
    pd.DataFrame({"customer_id":df.loc[Xte.index,"customer_id"],"actual":yte,"predicted":pred,"risk":probs,"region":Xte.region,"plan":Xte.plan}).to_csv(OUT/"test_predictions.csv",index=False)
    print("All artifacts created.",flush=True)
if __name__=="__main__":main()
