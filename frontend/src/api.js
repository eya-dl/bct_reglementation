// Client de l'API FastAPI. Le jeton de session reste dans sessionStorage :
// il disparaît à la fermeture de l'onglet.

const TOKEN_KEY = "bct_token";

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export const session = {
  get token() {
    return sessionStorage.getItem(TOKEN_KEY);
  },
  save(token) {
    sessionStorage.setItem(TOKEN_KEY, token);
  },
  clear() {
    sessionStorage.removeItem(TOKEN_KEY);
  },
};

async function request(method, path, body) {
  const headers = { "Content-Type": "application/json" };
  if (session.token) headers.Authorization = `Bearer ${session.token}`;
  const response = await fetch(`/api${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401) session.clear();
    throw new ApiError(response.status, errorMessage(data));
  }
  return data;
}

// FastAPI renvoie soit un texte, soit une liste d'erreurs de validation
export function errorMessage(data) {
  const detail = data?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) return detail.map((d) => d.msg).join(" ; ");
  return "Le service ne répond pas. Réessayez dans un instant.";
}

export const api = {
  options: () => request("GET", "/options"),
  register: (username, password) => request("POST", "/auth/register", { username, password }),
  login: (username, password) => request("POST", "/auth/login", { username, password }),
  me: () => request("GET", "/me"),
  deleteAccount: () => request("DELETE", "/me"),
  saveProfile: (profil, niveau) => request("PUT", "/me/profile", { profil, niveau }),
  conversations: () => request("GET", "/conversations"),
  messages: (id) => request("GET", `/conversations/${id}`),
  deleteConversation: (id) => request("DELETE", `/conversations/${id}`),
  ask: (question, conversationId) =>
    request("POST", "/ask", { question, conversation_id: conversationId ?? null }),
};
