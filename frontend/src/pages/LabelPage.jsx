import { useCallback, useEffect, useState } from "react";
import { apiFetch } from "../api.js";

const FAILURE_TYPES = [
  "wrong fact",
  "unsupported by source",
  "multiple correct answers",
  "ambiguous",
  "duplicate",
  "too easy",
  "boring",
  "unsafe",
];

export default function LabelPage({ adminToken }) {
  const [queue, setQueue] = useState(null);
  const [idx, setIdx] = useState(0);
  const [selectedFailures, setSelectedFailures] = useState([]);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  const loadQueue = useCallback(async () => {
    setError("");
    try {
      const data = await apiFetch("/api/admin/label/queue?sample_size=100&seed=42", {}, true);
      setQueue(data);
      const firstUnlabelled = data.items.findIndex((item) => !item.existing_verdict);
      setIdx(firstUnlabelled >= 0 ? firstUnlabelled : 0);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    if (adminToken) loadQueue();
  }, [adminToken, loadQueue]);

  const item = queue?.items?.[idx] || null;

  useEffect(() => {
    if (!item) return;
    setSelectedFailures(item.existing_failure_types || []);
    setNote(item.existing_note || "");
  }, [item?.question_id]);

  const submitVerdict = useCallback(
    async (verdict) => {
      if (!item || saving) return;
      if (verdict === "fail" && selectedFailures.length === 0) {
        setError("Select at least one failure type (keys 1-8) before submitting Fail.");
        return;
      }
      setSaving(true);
      setError("");
      try {
        await apiFetch(
          `/api/admin/label/${item.question_id}`,
          {
            method: "POST",
            body: JSON.stringify({
              verdict,
              failure_types: verdict === "fail" ? selectedFailures : [],
              note: note.trim() || null,
            }),
          },
          true
        );
        setQueue((prev) => {
          if (!prev) return prev;
          const items = prev.items.map((it, i) =>
            i === idx
              ? {
                  ...it,
                  existing_verdict: verdict,
                  existing_failure_types: verdict === "fail" ? selectedFailures : [],
                  existing_note: note.trim() || null,
                }
              : it
          );
          const labelledCount = items.filter((it) => it.existing_verdict).length;
          return {
            ...prev,
            items,
            labelled_count: labelledCount,
            remaining_count: items.length - labelledCount,
          };
        });
        if (idx + 1 < (queue?.items?.length || 0)) {
          setIdx((n) => n + 1);
        }
      } catch (err) {
        setError(err.message);
      } finally {
        setSaving(false);
      }
    },
    [idx, item, note, queue?.items?.length, saving, selectedFailures]
  );

  useEffect(() => {
    function onKeyDown(e) {
      if (!item) return;
      if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (e.key === "p") submitVerdict("pass");
      else if (e.key === "u") submitVerdict("unsure");
      else if (e.key === "f") submitVerdict("fail");
      else if (e.key === "ArrowLeft") setIdx((n) => Math.max(0, n - 1));
      else if (e.key === "ArrowRight") setIdx((n) => Math.min((queue?.items?.length || 1) - 1, n + 1));
      else if (e.key >= "1" && e.key <= "8") {
        const ft = FAILURE_TYPES[Number(e.key) - 1];
        setSelectedFailures((prev) =>
          prev.includes(ft) ? prev.filter((x) => x !== ft) : [...prev, ft]
        );
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [item, queue?.items?.length, submitVerdict]);

  if (!adminToken) {
    return (
      <section className="card">
        <h2>Blind Labelling</h2>
        <p className="subtitle">Enter your ADMIN_TOKEN on the Dashboard tab to unlock labelling.</p>
      </section>
    );
  }

  if (error && !queue) {
    return (
      <section className="card">
        <p className="status error">{error}</p>
        <button className="btn" onClick={loadQueue}>Retry</button>
      </section>
    );
  }

  if (!queue || queue.items.length === 0) {
    return (
      <section className="card">
        <h2>Blind Labelling</h2>
        <p className="subtitle">No non-demo generated questions available to label yet.</p>
      </section>
    );
  }

  return (
    <section className="card wide-card">
      <div className="meta-row">
        <strong>Blind Labelling</strong>
        <span className="pill muted">
          {queue.labelled_count} / {queue.total_in_queue} labelled
        </span>
        <span className="spacer" />
        <span className="small-muted">
          Item {idx + 1} of {queue.items.length}
        </span>
      </div>
      <p className="small-muted">
        Pipeline version and filter results are intentionally hidden. Shortcuts:
        <code> p</code> Pass, <code>u</code> Unsure, <code>1-8</code> toggle failure types,
        <code> f</code> Fail, arrows to navigate.
      </p>

      <div className="label-grid">
        <div>
          <h3>{item.text}</h3>
          <ol start={0} className="label-options">
            {item.options.map((opt, i) => (
              <li key={i} className={i === item.correct_index ? "marked-correct" : ""}>
                {opt} {i === item.correct_index && <strong>(marked answer)</strong>}
              </li>
            ))}
          </ol>
          <p><strong>Explanation:</strong> {item.explanation}</p>
          <p><strong>Evidence quote:</strong> “{item.evidence_quote}”</p>
          {item.existing_verdict && (
            <p className="pill">Saved verdict: {item.existing_verdict}</p>
          )}
        </div>

        <aside className="source-box">
          <strong>{item.topic_title}</strong> ({item.topic_category.replace(/_/g, " ")})
          <p>{item.source_text}</p>
          <a href={item.source_url} target="_blank" rel="noreferrer">Open Wikipedia page</a>
        </aside>
      </div>

      <div className="failure-chips">
        {FAILURE_TYPES.map((ft, i) => {
          const active = selectedFailures.includes(ft);
          return (
            <button
              key={ft}
              type="button"
              className={`chip ${active ? "active" : ""}`}
              onClick={() =>
                setSelectedFailures((prev) =>
                  prev.includes(ft) ? prev.filter((x) => x !== ft) : [...prev, ft]
                )
              }
            >
              {i + 1}. {ft}
            </button>
          );
        })}
      </div>

      <textarea
        className="note-input"
        placeholder="Optional note..."
        value={note}
        onChange={(e) => setNote(e.target.value)}
        rows={2}
      />

      {error && <p className="status error">{error}</p>}

      <div className="action-row wrap">
        <button className="btn" onClick={() => setIdx((n) => Math.max(0, n - 1))} disabled={idx === 0}>
          Prev
        </button>
        <button className="btn ok-btn" onClick={() => submitVerdict("pass")} disabled={saving}>
          Pass (p)
        </button>
        <button className="btn bad-btn" onClick={() => submitVerdict("fail")} disabled={saving}>
          Fail (f)
        </button>
        <button className="btn" onClick={() => submitVerdict("unsure")} disabled={saving}>
          Unsure (u)
        </button>
        <button
          className="btn"
          onClick={() => setIdx((n) => Math.min(queue.items.length - 1, n + 1))}
          disabled={idx >= queue.items.length - 1}
        >
          Next
        </button>
      </div>
    </section>
  );
}
