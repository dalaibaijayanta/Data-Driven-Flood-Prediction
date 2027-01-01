import http from "node:http";
import {Readable} from "node:stream";
import {mkdirSync} from "node:fs";
import {resolve,dirname} from "node:path";
import worker from "../dist/server/index.js";
import {sqliteDb} from "./sqlite_adapter.mjs";
const path=process.env.DATABASE_PATH||"results/flood_demo.sqlite";mkdirSync(dirname(resolve(path)),{recursive:true});
const arg=(name)=>{const i=process.argv.indexOf(name);return i>=0?process.argv[i+1]:undefined;};
const DB=sqliteDb(path),host=arg("--host")||process.env.HOST||"127.0.0.1",port=Number(arg("--port")||process.env.PORT||8080);
const server=http.createServer(async (req,res)=>{
  try{
    const headers=new Headers();for(const [k,v] of Object.entries(req.headers))if(v!==undefined)headers.set(k,Array.isArray(v)?v.join(", "):v);
    const url=new URL(req.url,"http://"+(req.headers.host||host+":"+port));
    const init={method:req.method,headers};
    if(!["GET","HEAD"].includes(req.method)){init.body=Readable.toWeb(req);init.duplex="half";}
    const response=await worker.fetch(new Request(url,init),{DB});
    res.writeHead(response.status,Object.fromEntries(response.headers.entries()));
    if(response.body)Readable.fromWeb(response.body).pipe(res);else res.end();
  }catch{res.writeHead(500,{"Content-Type":"application/json"});res.end('{"error":"Server failure"}');}
});
server.listen(port,host,()=>console.log("RiverFlow demo listening at http://"+host+":"+port));
for(const s of ["SIGINT","SIGTERM"])process.on(s,()=>server.close(()=>{DB.close();process.exit(0);}));
