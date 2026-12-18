import { useCallback, useEffect, useState } from "react";
import { api, session } from "./api.js";
import Login from "./components/Login.jsx";
import Sidebar from "./components/Sidebar.jsx";
import Chat from "./components/Chat.jsx";

export default function App() {
  const [user, setUser] = useState(null);           // { id, username, profile }
  const [checking, setChecking] = useState(Boolean(session.token));
  const [options, setOptions] = useState({ profils: {}, niveaux: {}, max_question_chars: 1500 });
  const [conversations, setConversations] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  const logout = useCallback(() => {
    session.clear();
    setUser(null);
    setConversations([]);
    setConversationId(null);
    setMessages([]);
  }, []);

  const loadConversations = useCallback(() => api.conversations().then(setConversations), []);

  // Au chargement : options publiques, puis reprise de la session si un jeton existe
  useEffect(() => {
    api.options().then(setOptions).catch(() => {});
    if (!session.token) return;
    api.me()
      .then((me) => {
        setUser(me);
        return loadConversations();
      })
      .catch(logout)
      .finally(() => setChecking(false));
  }, [loadConversations, logout]);

  async function onAuthenticated() {
    setUser(await api.me());
    await loadConversations();
  }

  async function openConversation(id) {
    setError("");
    setConversationId(id);
    setMessages(id ? await api.messages(id) : []);
  }

  async function deleteConversation(id) {
    await api.deleteConversation(id);
    if (id === conversationId) openConversation(null);
    loadConversations();
  }

  async function saveProfile(profil, niveau) {
    const profile = await api.saveProfile(profil, niveau);
    setUser((u) => ({ ...u, profile }));
  }

  async function ask(question) {
    setError("");
    setPending(true);
    setMessages((m) => [...m, { role: "user", content: question }]);
    try {
      const res = await api.ask(question, conversationId);
      setMessages((m) => [
        ...m,
        { role: "assistant", content: res.answer, sources: res.sources, cacheHit: res.cache_hit,
          validated: res.validated, seconds: res.seconds },
      ]);
      if (res.conversation_id !== conversationId) {
        setConversationId(res.conversation_id);
      }
      loadConversations();
    } catch (e) {
      if (e.status === 401) return logout();
      setMessages((m) => m.slice(0, -1));      // la question n'a pas abouti : on la retire
      setError(e.message);
    } finally {
      setPending(false);
    }
  }

  if (checking) return <div className="splash">Chargement…</div>;
  if (!user) return <Login onAuthenticated={onAuthenticated} />;

  return (
    <div className="layout">
      <Sidebar
        user={user}
        options={options}
        conversations={conversations}
        currentId={conversationId}
        onSelect={openConversation}
        onDelete={deleteConversation}
        onSaveProfile={saveProfile}
        onLogout={logout}
      />
      <Chat
        messages={messages}
        pending={pending}
        error={error}
        maxChars={options.max_question_chars}
        onAsk={ask}
      />
    </div>
  );
}
