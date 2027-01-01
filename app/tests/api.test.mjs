import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import worker,{predictFlow} from "../../dist/server/index.js";
import {sqliteDb} from "../sqlite_adapter.mjs";
const load=name=>JSON.parse(readFileSync(new URL("../generated/"+name,import.meta.url),"utf8"));
const model=load("demo_model.json"),fixtures=load("parity.json"),scenarios=load("demo_scenarios.json"),sample=scenarios[0];
const base="http://localhost";
const req=(path,opts={})=>new Request(base+path,opts);
const post=(data,cookie)=>req("/api/predict",{method:"POST",headers:{"Content-Type":"application/json",...(cookie?{Cookie:cookie}:{})},body:JSON.stringify(data)});
const body={mode:"synthetic_demo",scenario_id:sample.id,readings:sample.readings};
test("all 160 holdout rows match fitted Python model",()=>{
  let max=0;for(const row of fixtures){const diff=Math.abs(predictFlow(row.readings,model).predicted-row.expected);max=Math.max(diff,max);}
  assert.equal(fixtures.length,160);assert.ok(max<1e-8,"max difference "+max);
  console.log("Maximum absolute Python/Worker prediction difference:",max);
});
test("health, frontend, model and scenario endpoints",async()=>{
  const DB=sqliteDb();try{
    const health=await worker.fetch(req("/api/health"),{DB});assert.equal(health.status,200);assert.equal((await health.json()).database,"connected");
    const page=await worker.fetch(req("/"),{DB});assert.equal(page.status,200);assert.match(await page.text(),/River streamflow forecasting/);
    for(const p of ["/app.css","/app.js"])assert.equal((await worker.fetch(req(p),{DB})).status,200);
    const m=await (await worker.fetch(req("/api/model"),{DB})).json();assert.equal(m.demo_only,true);assert.equal(m.raw_columns.length,64);assert.equal(m.metrics.pso_svr.r2>0,true);
    const list=await (await worker.fetch(req("/api/scenarios"),{DB})).json();assert.equal(list.scenarios.length,5);assert.equal("readings" in list.scenarios[0],false);
    const one=await (await worker.fetch(req("/api/scenarios/"+sample.id),{DB})).json();assert.deepEqual(one.readings,sample.readings);
    assert.equal((await worker.fetch(req("/api/scenarios/not-found"),{DB})).status,404);
    assert.equal((await worker.fetch(req("/api/missing"),{DB})).status,404);
  }finally{DB.close();}
});
test("prediction calls the fitted model and persists history isolated by session",async()=>{
  const DB=sqliteDb();try{
    const initial=await (await worker.fetch(req("/api/history"),{DB})).json();assert.equal(initial.history.length,0);
    const resp=await worker.fetch(post(body),{DB});assert.equal(resp.status,201);
    const result=await resp.json(),cookie=resp.headers.get("Set-Cookie").split(";")[0];
    assert.ok(Math.abs(result.predicted-predictFlow(sample.readings,model).predicted)<1e-9);assert.equal(result.simulated_reference,sample.simulated_reference);
    const history=await (await worker.fetch(req("/api/history",{headers:{Cookie:cookie}}),{DB})).json();
    assert.equal(history.history.length,1);assert.equal(history.history[0].id,result.id);
    const isolated=await (await worker.fetch(req("/api/history"),{DB})).json();assert.equal(isolated.history.length,0);
    const changed={...body,readings:{...sample.readings,"CHSI2__0":111}};
    const next=await worker.fetch(post(changed,cookie),{DB});assert.equal(next.status,201);assert.equal((await next.json()).simulated_reference,null);
    assert.equal((await (await worker.fetch(req("/api/history",{headers:{Cookie:cookie}}),{DB})).json()).history.length,2);
  }finally{DB.close();}
});
test("invalid or real-world inputs are rejected, not saved",async()=>{
  const DB=sqliteDb();try{
    for(const data of [
      {...body,mode:"live"}, {...body,readings:{}},
      {...body,readings:{...sample.readings,"CHSI2__0":-4}},
      {...body,readings:{...sample.readings,"CHSI2__0":"100"}},
      {...body,readings:Object.fromEntries(model.raw_columns.map(k=>[k,null]))}
    ])assert.equal((await worker.fetch(post(data),{DB})).status,422);
    assert.equal((await worker.fetch(req("/api/predict",{method:"POST",body:"{}"}),{DB})).status,415);
    assert.equal((await worker.fetch(req("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:"{"}),{DB})).status,400);
    assert.equal((await worker.fetch(req("/api/predict",{method:"POST",headers:{"Content-Type":"application/json",Origin:"http://other"},body:JSON.stringify(body)}),{DB})).status,403);
    assert.equal((await worker.fetch(req("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:"x".repeat(21000)}),{DB})).status,413);
    assert.equal((await DB.prepare("SELECT COUNT(*) AS n FROM forecast_history").first()).n,0);
  }finally{DB.close();}
});
test("missing database returns 503 without fake success",async()=>{
  assert.equal((await worker.fetch(req("/api/health"),{})).status,503);
  assert.equal((await worker.fetch(post(body),{})).status,503);
});
