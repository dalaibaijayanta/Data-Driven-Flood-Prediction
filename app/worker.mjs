// Build combines this module with inference, model, scenarios and UI assets.
const MODEL=__MODEL_JSON__;
const SCENARIOS=__SCENARIOS_JSON__;
const HTML=__HTML_JSON__;
const CSS=__CSS_JSON__;
const CLIENT=__CLIENT_JSON__;
const SESSION_RE=/^[a-f0-9]{32}$/;
const headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer"};
function json(data,status=200,extra={}){return new Response(JSON.stringify(data),{status,headers:{...headers,"Content-Type":"application/json; charset=utf-8",...extra}});}
function asset(text,type){return new Response(text,{headers:{...headers,"Content-Type":type,"Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'"}});}
function session(req){const hit=(req.headers.get("Cookie")||"").match(/(?:^|;\s*)flood_session=([^;]+)/);return hit&&SESSION_RE.test(hit[1])?hit[1]:null;}
function newId(){return crypto.randomUUID().replaceAll("-","");}
function fail(msg,status=400){return json({error:msg,demo_only:true},status);}
function exact(a,b){return Object.keys(a).every(k=>a[k]===b[k]);}
function db(env){if(!env.DB) throw new Error("Database binding unavailable");return env.DB;}
async function handle(req,env){
  const url=new URL(req.url),path=url.pathname;
  if(req.method==="GET"&&path==="/")return asset(HTML,"text/html; charset=utf-8");
  if(req.method==="GET"&&path==="/app.css")return asset(CSS,"text/css; charset=utf-8");
  if(req.method==="GET"&&path==="/app.js")return asset(CLIENT,"text/javascript; charset=utf-8");
  if(req.method==="GET"&&path==="/api/health"){
    try{await db(env).prepare("SELECT id FROM forecast_history LIMIT 1").first();return json({status:"ok",database:"connected",model:MODEL.name,demo_only:true});}
    catch{return json({status:"degraded",database:"unavailable",demo_only:true},503);}
  }
  if(req.method==="GET"&&path==="/api/model")return json({name:MODEL.name,horizon_hours:48,demo_only:true,data_origin:MODEL.data_origin,stations:MODEL.stations,lags:MODEL.lags,raw_columns:MODEL.raw_columns,metrics:MODEL.metrics,counts:MODEL.counts,warning:"Synthetic research demonstration; not an operational flood warning."});
  if(req.method==="GET"&&path==="/api/scenarios")return json({scenarios:SCENARIOS.map(({readings,simulated_reference,...s})=>({...s,current_flow:readings["CHSI2__0"]})),demo_only:true});
  if(req.method==="GET"&&path.startsWith("/api/scenarios/")){
    const s=SCENARIOS.find(s=>s.id===path.slice("/api/scenarios/".length));
    return s?json({...s,demo_only:true}):fail("Scenario not found.",404);
  }
  if(req.method==="POST"&&path==="/api/predict"){
    const origin=req.headers.get("Origin");
    if(origin&&origin!==url.origin)return fail("Cross-origin predictions are not allowed.",403);
    if(!req.headers.get("Content-Type")?.toLowerCase().startsWith("application/json"))return fail("Send application/json.",415);
    const declared=Number(req.headers.get("Content-Length")||0);
    if(declared>20000)return fail("Request too large.",413);
    const reader=req.body?.getReader(); if(!reader)return fail("Missing JSON body.");
    let bytes=0, decoder=new TextDecoder(), payload="";
    try{while(true){const part=await reader.read();if(part.done)break;bytes+=part.value.byteLength;if(bytes>20000){await reader.cancel();return fail("Request too large.",413);}payload+=decoder.decode(part.value,{stream:true});}payload+=decoder.decode();}
    catch{return fail("Could not read request body.");}
    let body;try{body=JSON.parse(payload);}catch{return fail("Malformed JSON.");}
    if(!body||body.mode!=="synthetic_demo")return fail("Only explicitly synthetic demonstration inputs are accepted.",422);
    let result;try{result=predictFlow(body.readings,MODEL);}catch(e){return fail(e.message,422);}
    const s=SCENARIOS.find(s=>s.id===body.scenario_id);
    const reference=s&&exact(s.readings,body.readings)?s.simulated_reference:null;
    const id=newId(),sid=session(req)||newId(),time=new Date().toISOString();
    try{
      await db(env).prepare("INSERT INTO forecast_history(id,session_id,created_at,scenario_id,predicted,current_flow,missing_count,simulated_reference,model_name) VALUES(?,?,?,?,?,?,?,?,?)").bind(id,sid,time,s?.id||null,result.predicted,result.current_flow,result.missing_count,reference,MODEL.name).run();
      // Bound each anonymous session's saved history.
      await db(env).prepare("DELETE FROM forecast_history WHERE session_id=? AND id NOT IN (SELECT id FROM forecast_history WHERE session_id=? ORDER BY created_at DESC,id DESC LIMIT 30)").bind(sid,sid).run();
    }catch{return fail("Could not save prediction. Please try again.",503);}
    const cookie="flood_session="+sid+"; Path=/; HttpOnly; SameSite=Strict; Max-Age=2592000"+(url.protocol==="https:"?"; Secure":"");
    return json({...result,id,created_at:time,scenario_id:s?.id||null,simulated_reference:reference,model:MODEL.name,horizon_hours:48,demo_only:true,units:"simulated discharge units" },201,{"Set-Cookie":cookie});
  }
  if(req.method==="GET"&&path==="/api/history"){
    const sid=session(req);if(!sid)return json({history:[],demo_only:true});
    try{const r=await db(env).prepare("SELECT id,created_at,scenario_id,predicted,current_flow,missing_count,simulated_reference,model_name FROM forecast_history WHERE session_id=? ORDER BY created_at DESC,id DESC LIMIT 30").bind(sid).all();return json({history:r.results,demo_only:true});}
    catch{return fail("History database unavailable.",503);}
  }
  if(path.startsWith("/api/"))return fail("Endpoint not found.",404);
  return new Response("Not found",{status:404,headers});
}
export default { async fetch(req,env){try{return await handle(req,env);}catch{return fail("Unexpected server error.",500);}} };
