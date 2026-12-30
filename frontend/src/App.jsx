import { useEffect, useState } from "react";

export default function App() {
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch("/api/health")
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return res.json();
      })
      .then(setHealth)
      .catch((err) => setError(err.message));
  }, []);

  return (
    <main className="container">
      <section className="card">
        <h1>QuizLoop</h1>
        <p className="subtitle">Phase 1 skeleton — backend connection check</p>

        {error && (
          <p className="status error">Backend unreachable: {error}</p>
        )}

        {!error && !health && (
          <p className="status">Checking backend health…</p>
        )}

        {health && (
          <dl className="health-grid">
            <dt>API</dt>
            <dd>{health.status}</dd>
            <dt>Database</dt>
            <dd>{health.database}</dd>
            <dt>Tables created</dt>
            <dd>{health.tables_count}</dd>
            <dt>Gemini key set</dt>
            <dd>{health.gemini_key_configured ? "yes" : "no"}</dd>
            <dt>Admin token set</dt>
            <dd>{health.admin_token_configured ? "yes" : "no"}</dd>
          </dl>
        )}
      </section>
    </main>
  );
}
