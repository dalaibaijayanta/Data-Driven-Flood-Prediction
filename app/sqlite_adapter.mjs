// Local D1-compatible adapter for integration tests and a self-hosted demo.
import {DatabaseSync} from "node:sqlite";
import {readFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
export function sqliteDb(path=":memory:"){
  const sql=new DatabaseSync(path);
  sql.exec(readFileSync(fileURLToPath(new URL("../drizzle/0000_history.sql",import.meta.url)),"utf8"));
  return {
    close(){sql.close();},
    prepare(statement){const stmt=sql.prepare(statement);
      const bound=args=>({first:async()=>stmt.get(...args)||null,all:async()=>({results:stmt.all(...args)}),run:async()=>stmt.run(...args)});
      return {...bound([]),bind:(...args)=>bound(args)};
    }
  };
}
