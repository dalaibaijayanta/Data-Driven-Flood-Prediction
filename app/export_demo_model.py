"""Export the fitted synthetic PSO-SVR to portable JSON, with parity fixtures."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from src.forecasting import RAW_COLUMNS, STATIONS, LAGS, TARGET, predict_nonnegative

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"app/generated"
OUT.mkdir(parents=True, exist_ok=True)
bundle=joblib.load(ROOT/"models/demo_forecast.pkl")
meta=bundle["metadata"]
if meta.get("training_data_kind")!="synthetic_demo" or meta["champion"] not in {"pso_svr","svr"}:
    raise SystemExit("Export requires a trusted synthetic SVR champion; do not export real training data.")
p=bundle["model"]
f=p.named_steps["features"]
s=p.named_steps["scaler"]
reg=p.named_steps["regressor"]
svr=reg.regressor_
target_scale=reg.transformer_
def arr(x): return np.asarray(x,dtype=float).tolist()
model={
    "schema":1,"name":meta["champion"],"data_origin":"synthetic_demo","horizon_hours":48,
    "stations":list(STATIONS),"lags":[int(v) for v in LAGS],"raw_columns":list(RAW_COLUMNS),
    "medians":arr(f.imputer_.statistics_),"center":arr(s.center_),"scale":arr(s.scale_),
    "support_vectors":arr(svr.support_vectors_),"dual":arr(svr.dual_coef_[0]),
    "intercept":float(svr.intercept_[0]),"gamma":float(svr._gamma),
    "target_center":float(target_scale.center_[0]),"target_scale":float(target_scale.scale_[0]),
    "metrics":meta["holdout_metrics"],"counts":meta["counts"],
}
def dump(path,obj): path.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")
dump(OUT/"demo_model.json",model)
df=pd.read_csv(ROOT/"demo_data/synthetic_train.csv")
hold=df.iloc[int(len(df)*.8):].copy()
curr=hold["CHSI2__0"]
trend=curr-hold["CHSI2__-24"]
# Distinct selected examples from the simulated holdout, no look-ahead input.
selected=[]
for title, score in [("Low steady flow",-curr),("Rising river",trend),("High flow",curr),("Receding flow",-trend),("Sensor gaps",hold[list(RAW_COLUMNS)].isna().sum(axis=1))]:
    idx=next(i for i in score.sort_values(ascending=False).index if i not in [j for _,j in selected] and pd.notna(curr.loc[i]))
    selected.append((title,idx))
def readings(row):
    return {col:None if pd.isna(row[col]) else float(row[col]) for col in RAW_COLUMNS}
scenarios=[{"id":str(int(df.loc[i,"id"])),"name":title,"timestamp":df.loc[i,"timestamp"],
            "readings":readings(df.loc[i]),"simulated_reference":float(df.loc[i,TARGET])}
           for title,i in selected]
dump(OUT/"demo_scenarios.json",scenarios)
expected=predict_nonnegative(bundle["model"],hold)
fixtures=[{"readings":readings(row),"expected":float(pred)} for (_,row),pred in zip(hold.iterrows(),expected)]
dump(OUT/"parity.json",fixtures)
print("Exported",len(svr.support_vectors_),"support vectors, ",len(fixtures),"parity examples")
