# RiverFlow full-stack demonstration

RiverFlow is an **explicitly synthetic research demo**. The web application uses
the fitted PSO-SVR model exported from the enhanced Python training pipeline.
No live measurements, risk classification, or emergency recommendations are
provided. The example units are simulated; this is not a public safety system.

## Run locally or in a cloud coding workspace

Install Node.js 24 or later (for built-in SQLite). No Node packages are needed.

```bash
npm run build
npm test
npm start
```

Open http://127.0.0.1:8080. The server creates a SQLite history database under
`results/`. Set `PORT` and `DATABASE_PATH` to change defaults.

Python remains the training and source-of-truth runtime. To regenerate the
serving artifact after running the commands in [DEMO.md](DEMO.md):

```bash
python -m app.export_demo_model
npm run build
npm test
```

The exporter accepts the fitted **synthetic** SVR/PSO-SVR champion and exports
imputation/scaling parameters, support vectors, coefficients and representative
scenarios. It fails explicitly for other model architectures. Predictions of the
portable inference implementation are checked against all 160 synthetic holdout
predictions from Python. The deployment must not be treated as real-world
validation.

## API

| Method and path | Purpose |
| --- | --- |
| GET /api/health | Model and database readiness |
| GET /api/model | 64-column schema, horizon, candidate metrics, demo provenance |
| GET /api/scenarios | List simulated sample events |
| GET /api/scenarios/{id} | Get one full 64-reading input and synthetic reference |
| POST /api/predict | Validate input, run actual exported model, save result |
| GET /api/history | List up to 30 recent predictions scoped to browser session |

The predict body is JSON: `{"mode":"synthetic_demo","scenario_id":"...","readings":{...}}`.
All 64 station/lag fields must be present; supply a nonnegative number or null.
At most 16 missing fields, no completely missing station. A modified sample
returns no known reference. Invalid input returns 422; unavailable storage returns
503. The history stores output summaries, not raw readings, and a random
HttpOnly session cookie scopes access.

## Hosting

The application is a dependency-free ESM Worker. The Node server adapts the
same handler to local SQLite. On Cloudflare-based Sites hosting, bind a D1
database as `DB` and apply the ordered migration in root `drizzle/`. The build
embeds the UI, model, and scenarios into `dist/server/index.js` and copies the
SQL migration into `dist/drizzle/`. Sites packaging copies root migrations into the deployment archive under `dist/.openai/drizzle/`. Set `SITE_PROJECT_ID` or configure a private
hosting manifest at `.openai/hosting.json` on the deployment checkout; do not
commit private deployment identity or credentials to the public repository.

The existing thesis code and original test CSV are preserved.
