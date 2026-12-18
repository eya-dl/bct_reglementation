import { useState } from "react";
import { api, session } from "../api.js";

export default function Login({ onAuthenticated }) {
  const [mode, setMode] = useState("login");          // "login" | "register"
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      const call = mode === "login" ? api.login : api.register;
      const { token } = await call(username, password);
      session.save(token);
      await onAuthenticated();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login">
      <form className="login-card" onSubmit={submit}>
        <div className="brand">
          <span className="brand-mark">BCT</span>
          <div>
            <h1>Assistant Réglementaire des Changes</h1>
            <p>Réglementation des changes de la Banque Centrale de Tunisie</p>
          </div>
        </div>

        <div className="tabs" role="tablist">
          <button type="button" role="tab" aria-selected={mode === "login"}
                  className={mode === "login" ? "active" : ""} onClick={() => setMode("login")}>
            Connexion
          </button>
          <button type="button" role="tab" aria-selected={mode === "register"}
                  className={mode === "register" ? "active" : ""} onClick={() => setMode("register")}>
            Créer un compte
          </button>
        </div>

        <label>
          Identifiant
          <input value={username} onChange={(e) => setUsername(e.target.value)}
                 autoComplete="username" required />
        </label>
        <label>
          Mot de passe
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
                 autoComplete={mode === "login" ? "current-password" : "new-password"} required />
        </label>
        {mode === "register" && <p className="hint">Au moins 8 caractères.</p>}
        {error && <p className="error" role="alert">{error}</p>}

        <button className="primary" type="submit" disabled={busy}>
          {busy ? "Patientez…" : mode === "login" ? "Se connecter" : "Créer le compte"}
        </button>
      </form>
    </main>
  );
}
