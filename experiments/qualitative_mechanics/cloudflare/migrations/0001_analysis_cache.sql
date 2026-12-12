CREATE TABLE IF NOT EXISTS analysis_cache (
  scope TEXT PRIMARY KEY,
  payload_json TEXT NOT NULL,
  computed_at TEXT NOT NULL,
  computed_by TEXT NOT NULL,
  label_count INTEGER NOT NULL,
  FOREIGN KEY (computed_by) REFERENCES coaches(id)
);
