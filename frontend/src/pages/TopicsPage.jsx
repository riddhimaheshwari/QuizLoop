import { useCallback, useEffect, useState } from "react";
import { apiFetch } from "../api.js";

export default function TopicsPage({ adminToken }) {
  const [topics, setTopics] = useState([]);
  const [statusFilter, setStatusFilter] = useState("all");
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setError("");
    try {
      const qs = statusFilter === "all" ? "" : `?status=${statusFilter}`;
      const data = await apiFetch(`/api/admin/topics${qs}`, {}, true);
      setTopics(data);
    } catch (err) {
      setError(err.message);
    }
  }, [statusFilter]);

  useEffect(() => {
    if (adminToken) load();
  }, [adminToken, load]);

  async function override(id, newStatus) {
    setError("");
    try {
      await apiFetch(
        `/api/admin/topics/${id}/override`,
        { method: "POST", body: JSON.stringify({ status: newStatus }) },
        true
      );
      await load();
    } catch (err) {
      setError(err.message);
    }
  }

  if (!adminToken) {
    return (
      <section className="card">
        <h2>Topics</h2>
        <p className="subtitle">Enter your ADMIN_TOKEN on the Dashboard tab to manage topics.</p>
      </section>
    );
  }

  return (
    <section className="card wide-card">
      <div className="meta-row">
        <h2>Topics ({topics.length})</h2>
        <span className="spacer" />
        <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="all">All</option>
          <option value="accepted">Accepted</option>
          <option value="rejected">Rejected</option>
        </select>
        <button className="btn" onClick={load}>Refresh</button>
      </div>
      {error && <p className="status error">{error}</p>}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Title</th>
              <th>Category</th>
              <th>Set</th>
              <th>Status</th>
              <th>Reason</th>
              <th>Override</th>
            </tr>
          </thead>
          <tbody>
            {topics.map((t) => (
              <tr key={t.id}>
                <td>
                  <a href={t.source_url} target="_blank" rel="noreferrer">{t.title}</a>
                </td>
                <td>{t.category}</td>
                <td>{t.topic_set || "-"}</td>
                <td>{t.effective_status}</td>
                <td>{t.rejection_reason || "-"}</td>
                <td>
                  {t.effective_status === "rejected" ? (
                    <button className="btn small" onClick={() => override(t.id, "accepted")}>
                      Accept
                    </button>
                  ) : (
                    <button className="btn small" onClick={() => override(t.id, "rejected")}>
                      Reject
                    </button>
                  )}
                </td>
              </tr>
            ))}
            {topics.length === 0 && (
              <tr>
                <td colSpan={6} className="small-muted">No topics stored yet. Run the Phase 2 CLI fetcher.</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
