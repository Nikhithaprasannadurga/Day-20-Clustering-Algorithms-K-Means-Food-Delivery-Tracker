import json, time, statistics
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REQUIRED={"customer_id","orders_count","total_spend","avg_order_value","avg_delivery_minutes","avg_rating","avg_distance_km","discount_order_rate"}

def generate_customers(n,seed):
    if not isinstance(n,int) or n<100: raise ValueError("n_records must be an integer >= 100")
    rng=np.random.default_rng(seed); g=rng.choice(4,n,p=[.28,.27,.25,.20])
    params=[(3.5,180,39,4.2,3.2,.18),(14,320,34,4.4,4.8,.12),(7,650,42,4.0,5.5,.42),(22,230,29,4.6,2.8,.08)]
    cols=[np.zeros(n) for _ in range(6)]
    for i,(oc,av,dv,ra,di,dc) in enumerate(params):
        m=g==i; z=m.sum()
        cols[0][m]=rng.poisson(oc,z)+1
        cols[1][m]=rng.normal(av,av*.18,z).clip(60,1600)
        cols[2][m]=rng.normal(dv,6,z).clip(12,90)
        cols[3][m]=rng.normal(ra,.35,z).clip(1,5)
        cols[4][m]=rng.gamma(2,di/2,z).clip(.2,30)
        cols[5][m]=rng.beta(max(dc*18,1),max((1-dc)*18,1),z).clip(0,1)
    orders,aov,delivery,rating,distance,discount=cols
    return pd.DataFrame({"customer_id":np.arange(1,n+1),"orders_count":orders.astype(int),
      "total_spend":(orders*aov).clip(0,100000).round(2),"avg_order_value":aov.round(2),
      "avg_delivery_minutes":delivery.round(2),"avg_rating":rating.round(2),
      "avg_distance_km":distance.round(2),"discount_order_rate":discount.round(3)})

def validate_data(df):
    if df.empty: raise ValueError("Input data is empty")
    missing=REQUIRED-set(df.columns)
    if missing: raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.customer_id.isna().any() or df.customer_id.duplicated().any(): raise ValueError("customer_id must be non-null and unique")
    for c in REQUIRED-{"customer_id"}:
        x=pd.to_numeric(df[c],errors="coerce")
        if x.isna().any() or not np.isfinite(x).all() or (x<0).any(): raise ValueError(f"{c} must contain finite non-negative values")
    if (df.orders_count<1).any(): raise ValueError("orders_count must be >= 1")
    if ((df.avg_rating<1)|(df.avg_rating>5)).any(): raise ValueError("avg_rating must be between 1 and 5")
    if (df.discount_order_rate>1).any(): raise ValueError("discount_order_rate must be between 0 and 1")

def evaluate(df,kmin,kmax,seed,sample_size):
    validate_data(df)
    if kmin<2 or kmax<kmin or kmax>=len(df): raise ValueError("Require 2 <= k_min <= k_max < record count")
    features=["orders_count","total_spend","avg_order_value","avg_delivery_minutes","avg_rating","avg_distance_km","discount_order_rate"]
    scaled=StandardScaler().fit_transform(df[features].astype(float))
    if min(sample_size,len(df))<=kmax: raise ValueError("silhouette sample size must exceed k_max")
    rows=[]; models={}
    for k in range(kmin,kmax+1):
        model=KMeans(n_clusters=k,random_state=seed,n_init=10)
        labels=model.fit_predict(scaled)
        score=silhouette_score(scaled,labels,sample_size=min(sample_size,len(df)),random_state=seed)
        rows.append({"k":k,"inertia":float(model.inertia_),"silhouette":float(score)})
        models[k]=(model,labels)
    best=max(rows,key=lambda r:r["silhouette"])["k"]
    return rows,best,models

def run(settings_path="config/settings.json"):
    c=json.loads(Path(settings_path).read_text()); out=Path(c["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    timings=[]
    for i in range(c["benchmark_repeats"]):
        t=time.perf_counter(); df=generate_customers(c["n_records"],c["random_seed"]+i); gen=time.perf_counter()-t
        t=time.perf_counter(); rows,best,models=evaluate(df,c["k_min"],c["k_max"],c["random_seed"],c["silhouette_sample_size"]); cl=time.perf_counter()-t
        timings.append({"generation_seconds":gen,"clustering_silhouette_seconds":cl,"total_seconds":gen+cl})
    df=generate_customers(c["n_records"],c["random_seed"])
    rows,best,models=evaluate(df,c["k_min"],c["k_max"],c["random_seed"],c["silhouette_sample_size"])
    df["cluster_id"]=models[best][1]; df.to_csv(out/"customer_segments.csv",index=False)
    scores=pd.DataFrame(rows); scores.to_csv(out/"silhouette_scores.csv",index=False)
    profile=df.groupby("cluster_id").agg(customers=("customer_id","count"),avg_orders=("orders_count","mean"),avg_total_spend=("total_spend","mean"),avg_order_value=("avg_order_value","mean"),avg_delivery_minutes=("avg_delivery_minutes","mean"),avg_rating=("avg_rating","mean"),avg_distance_km=("avg_distance_km","mean"),avg_discount_rate=("discount_order_rate","mean")).round(3).reset_index()
    profile.to_csv(out/"cluster_profile.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.plot(scores.k,scores.silhouette,marker="o"); ax.set(xlabel="Number of clusters (k)",ylabel="Silhouette score",title="Silhouette score by cluster count"); ax.set_xticks(scores.k); ax.grid(True,alpha=.25); fig.tight_layout(); fig.savefig(out/"silhouette_plot.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(profile.cluster_id.astype(str),profile.customers); ax.set(xlabel="Cluster ID",ylabel="Customer count",title=f"Customer segment sizes (k={best})"); fig.tight_layout(); fig.savefig(out/"cluster_sizes.png",dpi=150); plt.close(fig)
    report={"records":len(df),"best_k":int(best),"best_silhouette":max(r["silhouette"] for r in rows),"silhouette_scores":rows,"cluster_profile":profile.to_dict("records"),"timings":timings,"median_generation_seconds":statistics.median(x["generation_seconds"] for x in timings),"median_clustering_and_silhouette_seconds":statistics.median(x["clustering_silhouette_seconds"] for x in timings),"median_total_seconds":statistics.median(x["total_seconds"] for x in timings),"silhouette_sample_size":min(c["silhouette_sample_size"],len(df))}
    (out/"run_report.json").write_text(json.dumps(report,indent=2))
    return report
