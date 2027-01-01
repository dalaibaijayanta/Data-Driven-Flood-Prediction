"use strict";
const $=id=>document.getElementById(id);
const fmt=(v,d=1)=>v===null||v===undefined||!Number.isFinite(Number(v))?"—":Number(v).toFixed(d);
const modelNames={pso_svr:"PSO-SVR (selected)",persistence:"Persistence baseline",svr:"Standalone SVR",bpnn:"BPNN",random_forest:"Random Forest",hist_gradient_boosting:"Gradient Boosting"};
let meta,scenarios=[],sample=null,working=false;
const svgNS="http://www.w3.org/2000/svg";
function svg(tag,attrs,text){const el=document.createElementNS(svgNS,tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);if(text!==undefined)el.textContent=text;return el;}
async function api(path,opts){const res=await fetch(path,opts);const data=await res.json();if(!res.ok)throw new Error(data.error||"Request failed ("+res.status+")");return data;}
function status(msg,err=false){$("actionStatus").textContent=msg;$("actionStatus").classList.toggle("error",err);}
function addCell(tr,text,tag="td"){const el=document.createElement(tag);el.textContent=text;tr.append(el);return el;}
function values(){const r={};for(const key of meta.raw_columns){const val=document.getElementById("in-"+key).value;r[key]=val.trim()===""?null:Number(val);}return r;}
function drawTrend(){
  const chart=$("trendChart");chart.replaceChildren();
  if(!meta)return;const r=values(), lags=[...meta.lags].reverse(), seen=lags.map(l=>r["CHSI2__"+l]).filter(v=>v!==null&&Number.isFinite(v));
  $("missing").textContent=Object.values(r).filter(v=>v===null).length+" missing readings";
  if(!seen.length){chart.append(svg("text",{x:25,y:100,fill:"#536774","font-size":16},"No available outlet readings"));return;}
  let lo=Math.min(...seen)*.95,hi=Math.max(...seen)*1.05;if(hi<=lo)hi=lo+1;
  const left=54,right=418,top=20,bottom=205;
  const x=l=>left+(l+60)/60*(right-left), y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
  for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4,yy=y(v);chart.append(svg("line",{x1:left,y1:yy,x2:right,y2:yy,stroke:"#d9e4e8"}),svg("text",{x:left-8,y:yy+5,"text-anchor":"end",fill:"#536774","font-size":14},fmt(v,0)));}
  let part=[];
  lags.forEach(l=>{const v=r["CHSI2__"+l];if(v===null||!Number.isFinite(v)){if(part.length>1)chart.append(svg("polyline",{points:part.join(" "),fill:"none",stroke:"#00666e","stroke-width":3}));part=[];return;}part.push(x(l)+","+y(v));chart.append(svg("circle",{cx:x(l),cy:y(v),r:4,fill:"#00666e"}));});
  if(part.length>1)chart.append(svg("polyline",{points:part.join(" "),fill:"none",stroke:"#00666e","stroke-width":3}));
  for(const l of [-60,-48,-36,-24,-12,0])chart.append(svg("text",{x:x(l),y:229,"text-anchor":"middle",fill:"#536774","font-size":14},l===0?"Now":l+"h"));
}
function drawBars(data){
  const chart=$("forecastChart");chart.replaceChildren();if(!data)return;
  const items=[["Current",data.current_flow,"#416689"],["Forecast",data.predicted,"#00818a"],["Reference",data.simulated_reference,"#7e8a91"]].filter(x=>x[1]!==null);
  const max=Math.max(1,...items.map(x=>x[1]))*1.08;
  items.forEach(([name,val,color],i)=>{const y=13+i*39;chart.append(svg("text",{x:3,y:y+17,fill:"#536774","font-size":14},name),svg("rect",{x:100,y,width:Math.max(1,250*val/max),height:23,rx:3,fill:color}),svg("text",{x:347,y:y+17,fill:"#17334a","font-size":15,"font-weight":700},fmt(val)));});
}
function tableInputs(){
  const head=$("telemetry").querySelector("thead"),body=$("telemetry").querySelector("tbody");
  const row=document.createElement("tr");addCell(row,"Station","th");
  meta.lags.forEach(l=>addCell(row,l===0?"Now":l+"h","th"));head.replaceChildren(row);body.replaceChildren();
  for(const station of meta.stations){const tr=document.createElement("tr");const h=addCell(tr,station,"th");h.scope="row";
    for(const lag of meta.lags){const key=station+"__"+lag,td=document.createElement("td"),input=document.createElement("input");input.type="number";input.min="0";input.max="1000000";input.step="any";input.placeholder="—";input.id="in-"+key;input.setAttribute("aria-label",station+" reading "+(lag===0?"now":Math.abs(lag)+" hours earlier"));input.addEventListener("input",()=>{drawTrend();clearResult();status("Readings changed. Run a new forecast to update the result.");});td.append(input);tr.append(td);}body.append(tr);
  }
}
function clearResult(){ $("current").textContent=meta?fmt(values()["CHSI2__0"]):"—";$("prediction").textContent="—";$("change").textContent="—";$("changeHelp").textContent="from current reading";$("comparison").textContent="Run a forecast to see the model output and simulated reference.";$("comparison").classList.add("empty");drawBars(null);}
async function loadScenario(){
  if(!$("scenario").value)return;working=true;setButtons();status("Loading scenario…");
  try{sample=await api("/api/scenarios/"+encodeURIComponent($("scenario").value));
    for(const key of meta.raw_columns)$("in-"+key).value=sample.readings[key]===null?"":sample.readings[key];
    $("timestamp").textContent=new Date(sample.timestamp).toLocaleString("en-IN",{timeZone:"UTC",dateStyle:"medium",timeStyle:"short"})+" UTC";
    clearResult();drawTrend();status("Scenario loaded. Review the readings, then run the forecast.");
  }catch(e){sample=null;status(e.message,true);}finally{working=false;setButtons();}
}
function setButtons(){$("predict").disabled=working||!sample;$("reset").disabled=working||!sample;$("scenario").disabled=working||!meta;}
async function loadHistory(){
  try{const data=await api("/api/history"),tb=$("historyTable").querySelector("tbody");tb.replaceChildren();
    if(!data.history.length){const tr=document.createElement("tr");const td=addCell(tr,"No predictions yet.");td.colSpan=5;tb.append(tr);return;}
    for(const h of data.history){const tr=document.createElement("tr");[new Date(h.created_at).toLocaleString("en-IN"),scenarios.find(s=>s.id===h.scenario_id)?.name||"Custom readings",fmt(h.current_flow),fmt(h.predicted),h.missing_count].forEach(v=>addCell(tr,v));tb.append(tr);}
  }catch(e){const tr=document.createElement("tr"),td=addCell(tr,e.message);td.colSpan=5;$("historyTable").querySelector("tbody").replaceChildren(tr);}
}
function benchmark(){const tb=$("benchmark").querySelector("tbody");tb.replaceChildren();
  const entries=Object.entries(meta.metrics).sort((a,b)=>a[1].rmse-b[1].rmse);
  for(const [name,m] of entries){const tr=document.createElement("tr");if(name===meta.name)tr.className="selected-model";[modelNames[name]||name,fmt(m.rmse,2),fmt(m.mae,2),fmt(m.r2,3),fmt(m.nse,3),fmt(m.peak_rmse,2)].forEach(v=>addCell(tr,v));tb.append(tr);}
  $("validationInfo").textContent=meta.counts.holdout+" held-out synthetic observations. Model chosen on the tuning set, not on these holdout results.";
}
async function run(){
  if(working||!sample)return;working=true;setButtons();status("Running the fitted model and saving the result…");
  try{const readings=values(),data=await api("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:"synthetic_demo",scenario_id:sample.id,readings})});
    $("current").textContent=fmt(data.current_flow);$("prediction").textContent=fmt(data.predicted);
    const change=data.current_flow===null?null:data.predicted-data.current_flow;
    $("change").textContent=change===null?"—":(change>0?"+":"")+fmt(change);
    $("changeHelp").textContent=change===null?"current reading missing":"simulated units";
    $("comparison").classList.remove("empty");$("comparison").textContent=data.simulated_reference===null?"Custom readings: no known simulated reference.":"Simulated reference: "+fmt(data.simulated_reference)+"  ·  Absolute error: "+fmt(Math.abs(data.predicted-data.simulated_reference));
    drawBars(data);status("Forecast complete and saved to the database.");await loadHistory();
  }catch(e){status(e.message,true);}finally{working=false;setButtons();}
}
async function init(){
  try{const [health,m,s]=await Promise.all([api("/api/health"),api("/api/model"),api("/api/scenarios")]);meta=m;scenarios=s.scenarios;$("serviceStatus").textContent=health.status==="ok"?"● Model and database ready":"Model unavailable";
    $("scenario").replaceChildren();for(const row of scenarios){const opt=document.createElement("option");opt.value=row.id;opt.textContent=row.name;$("scenario").append(opt);}tableInputs();benchmark();$("scenario").addEventListener("change",loadScenario);$("predict").addEventListener("click",run);$("reset").addEventListener("click",loadScenario);await loadScenario();await loadHistory();
  }catch(e){$("serviceStatus").textContent="Service unavailable";status(e.message,true);}
}
init();
