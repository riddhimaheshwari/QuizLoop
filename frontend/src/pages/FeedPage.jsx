import { useEffect, useRef, useState } from "react";
import { apiFetch } from "../api.js";

const SWIPE_THRESHOLD_PX = 60;

export default function FeedPage() {
  const [session, setSession] = useState(null);
  const [question, setQuestion] = useState(null);
  const [answerResult, setAnswerResult] = useState(null);
  const [selectedIndex, setSelectedIndex] = useState(null);
  const [liked, setLiked] = useState(false);
  const [done, setDone] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const shownAtRef = useRef(0);
  const touchStartYRef = useRef(null);

  useEffect(() => {
    const onUnload = () => {
      if (session?.session_id && navigator.sendBeacon) {
        const blob = new Blob([JSON.stringify({ type: "session_end" })], {
          type: "application/json",
        });
        navigator.sendBeacon(`/api/feed/sessions/${session.session_id}/events`, blob);
      }
    };
    window.addEventListener("pagehide", onUnload);
    return () => window.removeEventListener("pagehide", onUnload);
  }, [session]);

  async function startSession() {
    setLoading(true);
    setError("");
    setDone(false);
    try {
      const sess = await apiFetch("/api/feed/sessions", { method: "POST" });
      setSession(sess);
      await loadNext(sess.session_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function loadNext(sessionId) {
    setAnswerResult(null);
    setSelectedIndex(null);
    setLiked(false);
    const nextQ = await apiFetch(`/api/feed/sessions/${sessionId}/next`);
    if (!nextQ) {
      setQuestion(null);
      setDone(true);
      await apiFetch(`/api/feed/sessions/${sessionId}/events`, {
        method: "POST",
        body: JSON.stringify({ type: "session_end" }),
      });
      return;
    }
    setQuestion(nextQ);
    shownAtRef.current = Date.now();
    await apiFetch(`/api/feed/sessions/${sessionId}/events`, {
      method: "POST",
      body: JSON.stringify({ question_id: nextQ.question_id, type: "view" }),
    });
  }

  async function submitAnswer(idx) {
    if (!session || !question || answerResult) return;
    const elapsed = Math.max(0, Date.now() - shownAtRef.current);
    setSelectedIndex(idx);
    try {
      const res = await apiFetch(`/api/feed/sessions/${session.session_id}/events`, {
        method: "POST",
        body: JSON.stringify({
          question_id: question.question_id,
          type: "answer",
          selected_index: idx,
          time_ms: elapsed,
        }),
      });
      setAnswerResult(res);
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleSkipOrNext() {
    if (!session || !question) return;
    setLoading(true);
    setError("");
    try {
      if (!answerResult) {
        const elapsed = Math.max(0, Date.now() - shownAtRef.current);
        await apiFetch(`/api/feed/sessions/${session.session_id}/events`, {
          method: "POST",
          body: JSON.stringify({
            question_id: question.question_id,
            type: "skip",
            time_ms: elapsed,
          }),
        });
      }
      await loadNext(session.session_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleLike() {
    if (!session || !question || liked) return;
    setLiked(true);
    try {
      await apiFetch(`/api/feed/sessions/${session.session_id}/events`, {
        method: "POST",
        body: JSON.stringify({ question_id: question.question_id, type: "like" }),
      });
    } catch (err) {
      setError(err.message);
    }
  }

  function handleTouchStart(e) {
    touchStartYRef.current = e.touches[0].clientY;
  }

  function handleTouchEnd(e) {
    if (touchStartYRef.current === null) return;
    const deltaY = touchStartYRef.current - e.changedTouches[0].clientY;
    touchStartYRef.current = null;
    if (deltaY > SWIPE_THRESHOLD_PX && !loading) {
      handleSkipOrNext();
    }
  }

  if (!session) {
    return (
      <section className="card feed-intro">
        <h1>QuizLoop</h1>
        <p className="subtitle">Fast trivia generated from trending Wikipedia topics.</p>
        <p className="notice">
          Privacy note: gameplay is recorded anonymously (random session ID, no login,
          no personal data) to measure and improve question quality.
        </p>
        {error && <p className="status error">{error}</p>}
        <button className="btn primary full" onClick={startSession} disabled={loading}>
          {loading ? "Starting..." : "Start playing"}
        </button>
      </section>
    );
  }

  if (done) {
    return (
      <section className="card feed-intro">
        <h2>Round complete</h2>
        <p className="subtitle">
          You saw every accepted question in round {session.round_number ?? "current"}.
        </p>
        <button className="btn primary full" onClick={startSession} disabled={loading}>
          Play again
        </button>
      </section>
    );
  }

  if (!question) {
    return (
      <section className="card">
        <p className="status">Loading question...</p>
      </section>
    );
  }

  return (
    <section
      className="card feed-card"
      onTouchStart={handleTouchStart}
      onTouchEnd={handleTouchEnd}
    >
      <div className="meta-row">
        <span className="pill">{question.category.replace(/_/g, " ")}</span>
        <span className="pill muted">{question.difficulty}</span>
        <span className="spacer" />
        <span className="small-muted">{question.remaining_in_round} left</span>
      </div>

      <h2 className="question-text">{question.text}</h2>

      <div className="options-list">
        {question.options.map((opt, idx) => {
          let cls = "option-btn";
          if (answerResult) {
            if (idx === answerResult.correct_index) cls += " correct";
            else if (idx === selectedIndex && !answerResult.correct) cls += " wrong";
          }
          return (
            <button
              key={idx}
              className={cls}
              onClick={() => submitAnswer(idx)}
              disabled={Boolean(answerResult)}
            >
              {opt}
            </button>
          );
        })}
      </div>

      {answerResult && (
        <div className={`feedback ${answerResult.correct ? "ok" : "bad"}`}>
          <strong>{answerResult.correct ? "Correct!" : "Not quite."}</strong>{" "}
          {answerResult.explanation}
        </div>
      )}

      <div className="source-row">
        Source:{" "}
        <a href={question.source_url} target="_blank" rel="noreferrer">
          Wikipedia — {question.topic_title}
        </a>
      </div>

      {error && <p className="status error">{error}</p>}

      <div className="action-row">
        <button className={`btn ${liked ? "liked" : ""}`} onClick={handleLike} disabled={liked}>
          {liked ? "Liked" : "Like"}
        </button>
        <button className="btn primary" onClick={handleSkipOrNext} disabled={loading}>
          {answerResult ? "Next" : "Skip"}
        </button>
      </div>
      <p className="swipe-hint">Swipe up or tap {answerResult ? "Next" : "Skip"} for another question.</p>
    </section>
  );
}
