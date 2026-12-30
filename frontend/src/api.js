const TOKEN_STORAGE_KEY = "quizloop_admin_token";

export function getAdminToken() {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY) || "";
}

export function setAdminToken(token) {
  if (token) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token.trim());
  } else {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

export async function apiFetch(path, options = {}, useAdmin = false) {
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };
  if (useAdmin) {
    const token = getAdminToken();
    if (token) {
      headers["X-Admin-Token"] = token;
    }
  }
  const resp = await fetch(path, { ...options, headers });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data && data.detail) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  if (resp.status === 204) {
    return null;
  }
  return resp.json();
}
