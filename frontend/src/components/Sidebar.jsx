import { useState } from "react";

export default function Sidebar({ user, options, conversations, currentId, onSelect, onDelete,
                                  onSaveProfile, onLogout }) {
  const [saved, setSaved] = useState(false);

  async function change(field, value) {
    const profile = { ...user.profile, [field]: value };
    await onSaveProfile(profile.profil, profile.niveau);
    setSaved(true);
    setTimeout(() => setSaved(false), 1500);
  }

  return (
    <aside className="sidebar">
      <div className="brand small">
        <span className="brand-mark">BCT</span>
        <strong>Assistant des Changes</strong>
      </div>

      <button className="new-chat" onClick={() => onSelect(null)}>+ Nouvelle conversation</button>

      <section>
        <h2>Mon profil {saved && <span className="saved">enregistré</span>}</h2>
        <label>
          Je suis
          <select value={user.profile.profil} onChange={(e) => change("profil", e.target.value)}>
            {Object.entries(options.profils).map(([key, label]) => (
              <option key={key} value={key}>{label}</option>
            ))}
          </select>
        </label>
        <label>
          Niveau de détail
          <select value={user.profile.niveau} onChange={(e) => change("niveau", e.target.value)}>
            {Object.entries(options.niveaux).map(([key, label]) => (
              <option key={key} value={key}>{label}</option>
            ))}
          </select>
        </label>
      </section>

      <section className="history">
        <h2>Conversations</h2>
        {conversations.length === 0 && <p className="muted">Aucune conversation.</p>}
        <ul>
          {conversations.map((c) => (
            <li key={c.id} className={c.id === currentId ? "current" : ""}>
              <button className="link" onClick={() => onSelect(c.id)} title={c.title}>{c.title}</button>
              <button className="icon" aria-label={`Supprimer « ${c.title} »`} onClick={() => onDelete(c.id)}>
                ×
              </button>
            </li>
          ))}
        </ul>
      </section>

      <footer>
        <span>Connecté : <b>{user.username}</b></span>
        <button className="link" onClick={onLogout}>Se déconnecter</button>
      </footer>
    </aside>
  );
}
