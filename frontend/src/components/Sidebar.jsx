import { useState } from "react";
import { LOGO, Pillars } from "./Brand.jsx";

export default function Sidebar({ user, options, conversations, currentId, showSources,
                                  onToggleSources, onSelect, onDelete, onSaveProfile,
                                  onDeleteAccount, onLogout }) {
  const [confirmDelete, setConfirmDelete] = useState(false);

  function change(field, value) {
    const profile = { ...user.profile, [field]: value };
    onSaveProfile(profile.profil, profile.niveau);
  }

  return (
    <aside className="bct-sidebar">
      <div className="bct-sidebar-brand">
        <div className="bct-sidebar-crest">
          <img src={LOGO} alt="Emblème de la Banque Centrale de Tunisie" />
        </div>
        <Pillars />
      </div>

      <div className="bct-section-label">Utilisateur</div>
      <div className="bct-sidebar-user">Connecté : <b>{user.username}</b></div>
      <button className="bct-side-button" onClick={onLogout}>Se déconnecter</button>

      <div className="bct-section-label">Mon profil</div>
      <label className="bct-side-field">
        Je suis
        <select value={user.profile.profil} onChange={(e) => change("profil", e.target.value)}
                title="Adapte la forme des réponses (vocabulaire, points mis en avant), jamais les règles.">
          {Object.entries(options.profils).map(([key, label]) => (
            <option key={key} value={key}>{label}</option>
          ))}
        </select>
      </label>
      <label className="bct-side-field">
        Niveau de détail
        <select value={user.profile.niveau} onChange={(e) => change("niveau", e.target.value)}>
          {Object.entries(options.niveaux).map(([key, label]) => (
            <option key={key} value={key}>{label}</option>
          ))}
        </select>
      </label>

      <div className="bct-section-label">Conversations</div>
      <button className="bct-side-button" onClick={() => onSelect(null)}>＋ Nouvelle conversation</button>
      <ul className="bct-convs">
        {conversations.slice(0, 15).map((c) => (
          <li key={c.id}>
            <button className={c.id === currentId ? "current" : ""} onClick={() => onSelect(c.id)}
                    title={c.title}>
              {c.title}
            </button>
          </li>
        ))}
      </ul>
      {currentId !== null && (
        <button className="bct-side-button" onClick={() => onDelete(currentId)}>
          Supprimer cette conversation
        </button>
      )}

      <div className="bct-section-label">Affichage</div>
      <label className="bct-toggle">
        <input type="checkbox" checked={showSources} onChange={(e) => onToggleSources(e.target.checked)} />
        <span className="bct-toggle-track" aria-hidden="true" />
        Afficher les sources citées
      </label>

      <details className="bct-side-expander">
        <summary>Mes données</summary>
        <p>Supprime définitivement votre compte, votre profil et toutes vos conversations.</p>
        <label className="bct-check">
          <input type="checkbox" checked={confirmDelete} onChange={(e) => setConfirmDelete(e.target.checked)} />
          Je confirme la suppression
        </label>
        <button className="bct-side-button" disabled={!confirmDelete} onClick={onDeleteAccount}>
          Supprimer mon compte
        </button>
      </details>

      <div className="bct-sidebar-footer">
        Réponses générées par intelligence artificielle à partir du corpus réglementaire officiel
        de la BCT. Ne constitue pas un avis juridique.
      </div>
    </aside>
  );
}
