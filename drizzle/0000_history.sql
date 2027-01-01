CREATE TABLE IF NOT EXISTS forecast_history (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    scenario_id TEXT,
    predicted REAL NOT NULL,
    current_flow REAL,
    missing_count INTEGER NOT NULL,
    simulated_reference REAL,
    model_name TEXT NOT NULL
);
--> statement-breakpoint
CREATE INDEX IF NOT EXISTS forecast_history_session_time ON forecast_history(session_id, created_at DESC);
