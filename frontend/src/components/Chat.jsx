import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import { sourceTitle, uniqueSources } from "../sources.js";

const EXEMPLES = [
  "Quel est le montant de l'allocation touristique ?",
  "Un non-résident peut-il ouvrir un compte en devises ?",
  "Quel est le délai de rapatriement des recettes d'exportation ?",
];

// Étapes affichées pendant le traitement (le pipeline prend 10 à 60 s)
const ETAPES = [
  "Analyse de la question…",
  "Recherche dans la réglementation…",
  "Rédaction de la réponse…",
  "Vérification avec les textes cités…",
];

export default function Chat({ messages, pending, error, maxChars, onAsk }) {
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
    const timer = setInterval(() => setEtape((e) => Math.min(e + 1, ETAPES.length - 1)), 4000);
    return () => clearInterval(timer);
  }, [pending]);

  function submit(text) {
    const q = text.trim();
    if (!q || pending) return;
    setQuestion("");
    onAsk(q);
  }

  return (
    <main className="chat">
      <div className="messages">
        {messages.length === 0 && (
          <div className="welcome">
            <h1>Posez votre question sur la réglementation des changes</h1>
            <p>Les réponses s'appuient sur les textes officiels de la BCT, cités en source.</p>
            <div className="examples">
              {EXEMPLES.map((e) => (
                <button key={e} onClick={() => submit(e)} disabled={pending}>{e}</button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m, i) => (
          <Message key={i} message={m} />
        ))}

        {pending && (
          <div className="bubble assistant pending" aria-live="polite">
            <span className="spinner" /> {ETAPES[etape]}
          </div>
        )}
        {error && <p className="error" role="alert">{error}</p>}
        <div ref={bottom} />
      </div>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); submit(question); }}>
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(question); }
          }}
          maxLength={maxChars}
          rows={2}
          placeholder="Ex : Quelles sont les modalités de rapatriement des devises à l'export ?"
          aria-label="Votre question"
        />
        <button className="primary" type="submit" disabled={pending || !question.trim()}>Envoyer</button>
      </form>
      <p className="disclaimer">
        Réponses fournies à titre indicatif : elles ne remplacent pas les textes officiels publiés par la BCT
        et au JORT.
      </p>
    </main>
  );
}

function Message({ message }) {
  if (message.role === "user") {
    return <div className="bubble user">{message.content}</div>;
  }
  const sources = uniqueSources(message.sources);
  return (
    <div className="bubble assistant">
      {/* react-markdown n'interprète pas le HTML brut : pas d'injection de script */}
      <Markdown>{message.content}</Markdown>
      <div className="meta">
        {message.cacheHit && <span className="badge">Réponse déjà vérifiée (cache)</span>}
        {message.seconds !== undefined && !message.cacheHit && <span>{message.seconds} s</span>}
      </div>
      {sources.length > 0 && (
        <details className="sources">
          <summary>Sources ({sources.length})</summary>
          {sources.map((s, i) => (
            <div className="source" key={i}>
              <div className="source-title">{sourceTitle(s)}{s.article && <span> — {s.article}</span>}</div>
              <p>{s.extrait}</p>
            </div>
          ))}
        </details>
      )}
    </div>
  );
}
