import { useState } from "react";
import { getAdminToken } from "./api.js";
import DashboardPage from "./pages/DashboardPage.jsx";
import FeedPage from "./pages/FeedPage.jsx";
import LabelPage from "./pages/LabelPage.jsx";
import TopicsPage from "./pages/TopicsPage.jsx";

const TABS = [
  { id: "feed", label: "Play" },
  { id: "label", label: "Label" },
  { id: "topics", label: "Topics" },
  { id: "dashboard", label: "Dashboard" },
];

export default function App() {
  const [tab, setTab] = useState("feed");
  const [adminToken, setAdminToken] = useState(getAdminToken());

  return (
    <div className="shell">
      <header className="topbar">
        <span className="brand">QuizLoop</span>
        <nav className="tabs">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={`tab-btn ${tab === t.id ? "active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="container">
        {tab === "feed" && <FeedPage />}
        {tab === "label" && <LabelPage adminToken={adminToken} />}
        {tab === "topics" && <TopicsPage adminToken={adminToken} />}
        {tab === "dashboard" && (
          <DashboardPage adminToken={adminToken} onTokenChange={setAdminToken} />
        )}
      </main>
    </div>
  );
}
