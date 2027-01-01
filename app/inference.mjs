// Exact portable inference for the exported scikit-learn RBF SVR pipeline.
const mean = a => a.reduce((s,x)=>s+x,0)/a.length;
function std(a) { const m=mean(a); return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1)); }
export function validateReadings(readings, model) {
  if (!readings || typeof readings !== "object" || Array.isArray(readings)) throw new Error("Readings must be an object.");
  const keys=Object.keys(readings);
  if (keys.length!==model.raw_columns.length || model.raw_columns.some(k=>!Object.hasOwn(readings,k))) throw new Error("Provide exactly all 64 station/lag readings.");
  const raw=model.raw_columns.map(k=>{
    const v=readings[k];
    if(v===null) return null;
    if(typeof v!=="number"||!Number.isFinite(v)||v<0||v>1000000) throw new Error("Invalid reading: "+k+". Use a number from 0 to 1000000 or null.");
    return v;
  });
  if(raw.filter(v=>v===null).length>16) throw new Error("Too many missing sensor readings (maximum 16).");
  for(const station of model.stations) if(model.lags.every(lag=>readings[station+"__"+lag]===null)) throw new Error("All readings missing for "+station+".");
  return raw;
}
export function predictFlow(readings, model) {
  const original=validateReadings(readings,model);
  const filled=original.map((v,i)=>v===null?model.medians[i]:v);
  const values=Object.fromEntries(model.raw_columns.map((k,i)=>[k,filled[i]]));
  const features=[...filled];
  for(const station of model.stations){
    const at=lag=>values[station+"__"+lag];
    const a=model.lags.map(at);
    features.push(at(0)-at(-6),at(0)-at(-24),mean(a),Math.max(...a),std(a));
  }
  const now=model.stations.map(s=>values[s+"__0"]);
  features.push(mean(now),Math.max(...now),std(now));
  for(const station of model.stations){
    const at=lag=>values[station+"__"+lag];
    features.push(model.lags.filter(lag=>readings[station+"__"+lag]===null).length,(at(0)-at(-12))/12,(at(0)-at(-60))/60);
  }
  if(features.length!==model.center.length) throw new Error("Exported feature dimension mismatch.");
  const z=features.map((v,i)=>(v-model.center[i])/model.scale[i]);
  let y=model.intercept;
  for(let i=0;i<model.support_vectors.length;i++){
    const sv=model.support_vectors[i];
    let d=0;
    for(let j=0;j<z.length;j++) d+=(z[j]-sv[j])**2;
    y+=model.dual[i]*Math.exp(-model.gamma*d);
  }
  const forecast=Math.max(0,y*model.target_scale+model.target_center);
  if(!Number.isFinite(forecast)) throw new Error("Model returned invalid output.");
  return {predicted:forecast,current_flow:readings["CHSI2__0"],missing_count:original.filter(v=>v===null).length};
}
