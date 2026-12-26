"""Reproduce model comparison and hyperparameter tuning on the supplied fictional records."""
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
    def matrix_chart(models,name):
        fig,axs=plt.subplots(1,len(models),figsize=(5*len(models),4),squeeze=False)
        for ax,(label,m) in zip(axs[0],models):
            cm=confusion_matrix(yte,m.predict(Xte),labels=[0,1])
            ax.imshow(cm,cmap="GnBu",vmin=0,vmax=cm.max())
            for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center",fontweight="bold",color="white" if v>cm.max()*.55 else "#172554",fontsize=17)
            ax.set(xticks=[0,1],xticklabels=["Stay","Churn"],yticks=[0,1],yticklabels=["Stay","Churn"],xlabel="Predicted",ylabel="Actual",title=label)
        savefig(name)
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

if __name__=="__main__":
    main()
