import {readFileSync,writeFileSync,mkdirSync,cpSync,existsSync} from "node:fs";
import {resolve,dirname} from "node:path";
import {fileURLToPath} from "node:url";
const dir=dirname(fileURLToPath(import.meta.url)), root=resolve(dir,".."), dest=resolve(root,"dist");
const read=p=>readFileSync(resolve(dir,p),"utf8");
const sources={
 "__MODEL_JSON__":read("generated/demo_model.json").trim(),
 "__SCENARIOS_JSON__":read("generated/demo_scenarios.json").trim(),
 "__HTML_JSON__":JSON.stringify(read("public/index.html")),
 "__CSS_JSON__":JSON.stringify(read("public/app.css")),
 "__CLIENT_JSON__":JSON.stringify(read("public/app.js"))
};
let worker=read("worker.mjs");
for(const [key,value] of Object.entries(sources))worker=worker.replace(key,()=>value);
mkdirSync(resolve(dest,"server"),{recursive:true});
writeFileSync(resolve(dest,"server/index.js"),read("inference.mjs")+"\n"+worker);
cpSync(resolve(root,"drizzle"),resolve(dest,"drizzle"),{recursive:true});
const manifest=resolve(root,".openai/hosting.json");
const project=process.env.SITE_PROJECT_ID||(existsSync(manifest)?JSON.parse(readFileSync(manifest,"utf8")).project_id:null);
if(project){mkdirSync(resolve(dest,".openai"),{recursive:true});writeFileSync(resolve(dest,".openai/hosting.json"),JSON.stringify({project_id:project,d1:"DB"},null,2));}
console.log("Built Worker, model, app assets, and ordered SQL migrations.");
