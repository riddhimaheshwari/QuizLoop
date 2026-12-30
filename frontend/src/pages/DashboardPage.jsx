import { useCallback, useEffect, useState } from "react";
import { apiFetch, setAdminToken } from "../api.js";

function fmtPct(rate, num, den) {
  if (rate === null || rate === undefined) return "n/a";
  return `${(rate * 100).toFixed(1)}% (${num}/${den})`;
}

export default function DashboardPage({ adminToken, onTokenChange }) {
  const [tokenInput, setTokenInput] = useState(adminToken);
  const [includeDemo, setIncludeDemo] = useState(false);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setError("");
    try {
      const res = await apiFetch(
        `/api/admin/dashboard?include_demo=${includeDemo ? "true" : "false"}`,
        {},
        true
      );
      setData(res);
    } catch (err) {
      setError(err.message);
      setData(null);
    }
  }, [includeDemo]);

  useEffect(() => {
    if (adminToken) load();
  }, [adminToken, load]);

  function saveToken(e) {
    e.preventDefault();
    setAdminToken(tokenInput);
    onTokenChange(tokenInput.trim());
  }

  return (
    <section className="card wide-card">
      <h2>Admin Dashboard</h2>
      <form className="token-row" onSubmit={saveToken}>
        <input
          type="password"
          placeholder="ADMIN_TOKEN"
          value={tokenInput}
          onChange={(e) => setTokenInput(e.target.value)}
        />
        <button className="btn primary" type="submit">Unlock</button>
        <label className="checkbox-inline">
          <input
            type="checkbox"
            checked={includeDemo}
            onChange={(e) => setIncludeDemo(e.target.checked)}
          />
          Show DEMO data
        </label>
      </form>

      {includeDemo && (
        <p className="warning-banner">
          DEMO mode is enabled. Records with <code>is_demo = true</code> are excluded from all real evaluation reports.
        </p>
      )}
      {error && <p className="status error">{error}</p>}

      {data && (
        <>
          <h3>Performance by Round and Arm</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Round</th>
                  <th>Arm</th>
                  <th>Players</th>
                  <th>Seen</th>
                  <th>Answer Rate</th>
                  <th>Skip Rate</th>
                  <th>Accuracy</th>
                  <th>Median Time</th>
                  <th>Likes</th>
                  <th>Note</th>
                </tr>
              </thead>
              <tbody>
                {data.rounds.map((r, i) => (
                  <tr key={i}>
                    <td>{r.round_number ?? "-"}</td>
                    <td>{r.arm}</td>
                    <td>{r.players}</td>
                    <td>{r.questions_seen}</td>
                    <td>{fmtPct(r.answer_rate, r.answer_count, r.questions_seen)}</td>
                    <td>{fmtPct(r.skip_rate, r.skip_count, r.questions_seen)}</td>
                    <td>{fmtPct(r.accuracy, r.correct_count, r.answer_count)}</td>
                    <td>{r.median_time_ms !== null ? `${(r.median_time_ms / 1000).toFixed(1)}s` : "n/a"}</td>
                    <td>{r.likes}</td>
                    <td>
                      {r.small_sample_warning ? "Small sample" : "OK"}
                      {r.demo_sessions > 0 ? ` (${r.demo_sessions} demo)` : ""}
                    </td>
                  </tr>
                ))}
                {data.rounds.length === 0 && (
                  <tr>
                    <td colSpan={10} className="small-muted">No sessions recorded yet.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <h3>Thompson Sampling Posteriors (bandit arm only)</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Alpha (1 + answered)</th>
                  <th>Beta (1 + skipped/abandoned)</th>
                  <th>Trials</th>
                  <th>Mean Reward</th>
                </tr>
              </thead>
              <tbody>
                {data.bandit_posteriors.map((p) => (
                  <tr key={p.category}>
                    <td>{p.category}</td>
                    <td>{p.alpha}</td>
                    <td>{p.beta}</td>
                    <td>{p.trials}</td>
                    <td>{p.mean_reward.toFixed(3)}</td>
                  </tr>
                ))}
                {data.bandit_posteriors.length === 0 && (
                  <tr>
                    <td colSpan={5} className="small-muted">No bandit-arm observations yet.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
