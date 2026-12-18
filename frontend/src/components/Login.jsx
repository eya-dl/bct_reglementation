import { useState } from "react";
import { api, session } from "../api.js";
import { Masthead } from "./Brand.jsx";

export default function Login({ onAuthenticated }) {
  const [mode, setMode] = useState("login");          // "login" | "register"
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function switchTo(next) {
    setMode(next);
    setError("");
    setConfirm("");
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    if (mode === "register" && password !== confirm) {
      setError("Les deux mots de passe sont différents.");
      return;
    }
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
    <div className="login-page">
      <Masthead />
      <main className="login">
        <div className="bct-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={mode === "login"}
                  className={mode === "login" ? "active" : ""} onClick={() => switchTo("login")}>
            Se connecter
          </button>
          <button type="button" role="tab" aria-selected={mode === "register"}
                  className={mode === "register" ? "active" : ""} onClick={() => switchTo("register")}>
            Créer un compte
          </button>
        </div>

        <form className="bct-form" onSubmit={submit}>
          <label>
            Identifiant
            <input value={username} onChange={(e) => setUsername(e.target.value)}
                   autoComplete="username" required />
            {mode === "register" && <small>3 à 32 caractères : lettres, chiffres, . _ -</small>}
          </label>
          <label>
            Mot de passe
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
                   autoComplete={mode === "login" ? "current-password" : "new-password"} required />
            {mode === "register" && <small>Au moins 8 caractères</small>}
          </label>
          {mode === "register" && (
            <label>
              Confirmer le mot de passe
              <input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)}
                     autoComplete="new-password" required />
            </label>
          )}
          {error && <p className="bct-alert" role="alert">{error}</p>}
          <button className="bct-submit" type="submit" disabled={busy}>
            {busy ? "Patientez…" : mode === "login" ? "Se connecter" : "Créer le compte"}
          </button>
        </form>

        <p className="bct-caption">
          Vos conversations et votre profil sont enregistrés localement, et visibles uniquement
          depuis votre compte.
        </p>
      </main>
    </div>
  );
}
