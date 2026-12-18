import { useCallback, useEffect, useState } from "react";
import { api, session } from "./api.js";
import Login from "./components/Login.jsx";
import Sidebar from "./components/Sidebar.jsx";
import Chat from "./components/Chat.jsx";

const SOURCES_KEY = "bct_show_sources";

export default function App() {
  const [user, setUser] = useState(null);           // { id, username, profile }
  const [checking, setChecking] = useState(Boolean(session.token));
  const [options, setOptions] = useState({ profils: {}, niveaux: {}, max_question_chars: 1500 });
  const [conversations, setConversations] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [pending, setPending] = useState(false);
  const [notice, setNotice] = useState("");
  const [showSources, setShowSources] = useState(localStorage.getItem(SOURCES_KEY) !== "false");

  const logout = useCallback(() => {
    session.clear();
    setUser(null);
    setConversations([]);
    setConversationId(null);
    setMessages([]);
    setNotice("");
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
    setConversationId(null);
    setMessages([]);
    await loadConversations();
  }

  async function openConversation(id) {
    if (pending) return;
    setNotice("");
    setConversationId(id);
    const loaded = id ? await api.messages(id) : [];
    setMessages(loaded.map((m) => ({ ...m, sources: m.sources || [] })));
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

  async function deleteAccount() {
    await api.deleteAccount();
    logout();
  }

  function toggleSources(value) {
    setShowSources(value);
    localStorage.setItem(SOURCES_KEY, String(value));
  }

  async function ask(question) {
    setNotice("");
    setPending(true);
    setMessages((m) => [...m, { role: "user", content: question }]);
    try {
      const res = await api.ask(question, conversationId);
      setMessages((m) => [
        ...m,
        { role: "assistant", content: res.answer, sources: res.sources, cacheHit: res.cache_hit },
      ]);
      setConversationId(res.conversation_id);
      loadConversations();
    } catch (e) {
      if (e.status === 401) return logout();
      if (e.status === 503 || e.status >= 500 || !e.status) {
        // Panne du service : message d'excuse dans la conversation, comme dans Streamlit
        setMessages((m) => [...m, { role: "assistant", error: true }]);
      } else {
        // Quota, question refusée… : la question n'a pas été traitée
        setMessages((m) => m.slice(0, -1));
        setNotice(e.message);
      }
    } finally {
      setPending(false);
    }
  }

  if (checking) return <div className="splash">Chargement…</div>;
  if (!user) return <Login onAuthenticated={onAuthenticated} />;

  return (
    <div className="bct-layout">
      <Sidebar
        user={user}
        options={options}
        conversations={conversations}
        currentId={conversationId}
        showSources={showSources}
        onToggleSources={toggleSources}
        onSelect={openConversation}
        onDelete={deleteConversation}
        onSaveProfile={saveProfile}
        onDeleteAccount={deleteAccount}
        onLogout={logout}
      />
      <Chat
        username={user.username}
        messages={messages}
        pending={pending}
        notice={notice}
        showSources={showSources}
        maxChars={options.max_question_chars}
        onAsk={ask}
      />
    </div>
  );
}
