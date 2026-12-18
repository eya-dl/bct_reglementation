import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import { sourceTitle, uniqueSources } from "../sources.js";
import { AssistantAvatar, Masthead, UserAvatar } from "./Brand.jsx";

const CORPUS_URL = "https://www.bct.gov.tn/";

const EXEMPLES = [
  "Quel est le montant de l'allocation touristique ?",
  "Quelles sont les peines prévues en cas d'infraction à la réglementation des changes ?",
  "Quel est le délai de rapatriement des recettes d'exportation ?",
];

// Étapes affichées pendant le traitement (10 à 60 s), mêmes libellés que Streamlit
const ETAPES = [
  ["Analyse de votre question…", "Compréhension du sujet réglementaire"],
  ["Recherche dans la réglementation des changes…", "Consultation du corpus officiel BCT (1975–2024)"],
  ["Rédaction de la réponse…", "Vérification de la cohérence avec les textes cités"],
];

export default function Chat({ username, messages, pending, notice, showSources, maxChars, onAsk }) {
  const [question, setQuestion] = useState("");
  const [etape, setEtape] = useState(0);
  const bottom = useRef(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pending]);

  useEffect(() => {
    if (!pending) {
      setEtape(0);
      return undefined;
    }
    const timer = setInterval(() => setEtape((e) => Math.min(e + 1, ETAPES.length - 1)), 6000);
    return () => clearInterval(timer);
  }, [pending]);

  function submit(text) {
    const q = text.trim();
    if (!q || pending) return;
    setQuestion("");
    onAsk(q);
  }

  return (
    <main className="bct-main">
      <Masthead />

      <div className="bct-content">
        {messages.length === 0 && !pending && (
          <div className="bct-welcome">
            <p>Posez votre question sur la réglementation des changes : la réponse s'appuie sur
              les textes officiels de la BCT, cités en source.</p>
            <div className="bct-examples">
              {EXEMPLES.map((e) => (
                <button key={e} onClick={() => submit(e)}>{e}</button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m, i) => (
          <Message key={i} message={m} username={username} showSources={showSources} />
        ))}

        {pending && (
          <Bubble role="assistant" username={username}>
            <div className="bct-search-box" aria-live="polite">
              <div className="bct-spinner" />
              <div>
                <div className="bct-search-step">{ETAPES[etape][0]}</div>
                <div className="bct-search-caption">{ETAPES[etape][1]}</div>
              </div>
            </div>
          </Bubble>
        )}
        <div ref={bottom} />
      </div>

      <div className="bct-dock">
        {notice && <p className="bct-warning" role="alert">{notice}</p>}
        <div className="bct-dock-row">
        <a className="bct-corpus-fab" href={CORPUS_URL} target="_blank" rel="noopener noreferrer"
           title="Consulter le corpus réglementaire original" aria-label="Consulter le corpus réglementaire original">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
            <polyline points="14 2 14 8 20 8" />
            <path d="M9 13h6" />
            <path d="M9 17h6" />
          </svg>
        </a>
        <form className="bct-input-wrap" onSubmit={(e) => { e.preventDefault(); submit(question); }}>
          <div className="bct-chat-input">
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(question); }
              }}
              maxLength={maxChars}
              rows={1}
              placeholder="Ex : Quelles sont les modalités de rapatriement des devises à l'export ?"
              aria-label="Votre question"
            />
            <button type="submit" disabled={pending || !question.trim()} aria-label="Envoyer">
              <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 11.5 21 3l-8.5 18-2.2-7.3z" /></svg>
            </button>
          </div>
        </form>
        </div>
        <div className="bct-footer">
          Les réponses générées par cet assistant sont fournies à titre indicatif et ne se substituent
          pas aux textes officiels publiés par la Banque Centrale de Tunisie et au Journal Officiel de
          la République Tunisienne (JORT).
        </div>
      </div>

    </main>
  );
}

function Bubble({ role, username, children }) {
  const isUser = role === "user";
  return (
    <div className={`bct-row ${isUser ? "user" : "assistant"}`}>
      <div className={`bct-bubble ${isUser ? "user" : "assistant"}`}>
        <div className="bct-bubble-header">
          {isUser ? <UserAvatar name={username} /> : <AssistantAvatar />}
          <span className="bct-bubble-name">{isUser ? username : "Assistant BCT"}</span>
        </div>
        {children}
      </div>
    </div>
  );
}

function Message({ message, username, showSources }) {
  if (message.role === "user") {
    return <Bubble role="user" username={username}><p className="bct-user-text">{message.content}</p></Bubble>;
  }
  if (message.error) {
    return (
      <Bubble role="assistant" username={username}>
        <div className="bct-error-box">
          <div className="bct-error-icon" aria-hidden="true">🕐</div>
          <div>
            <div className="bct-error-title">Service momentanément indisponible</div>
            <div className="bct-error-text">
              Nous sommes désolés, l'assistant n'est pas disponible pour le moment.
              Veuillez réessayer ultérieurement.
            </div>
          </div>
        </div>
      </Bubble>
    );
  }
  const sources = uniqueSources(message.sources);
  return (
    <Bubble role="assistant" username={username}>
      {/* react-markdown n'interprète pas le HTML brut : pas d'injection de script */}
      <div className="bct-answer"><Markdown>{message.content}</Markdown></div>
      {message.cacheHit && <div className="bct-cache-note">Réponse déjà vérifiée, réutilisée instantanément</div>}
      {showSources && sources.length > 0 && (
        <details className="bct-expander">
          <summary>📄 {sources.length} source(s) citée(s)</summary>
          {sources.map((s, i) => (
            <div className="source-card" key={i}>
              <div className="source-ref">{sourceTitle(s)}</div>
              <div className="source-article">{s.article || "Référence non numérotée"}</div>
              <div className="source-text">{s.extrait}</div>
            </div>
          ))}
        </details>
      )}
    </Bubble>
  );
}
