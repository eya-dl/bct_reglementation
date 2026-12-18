// Éléments d'identité visuelle repris de l'interface Streamlit :
// emblème BCT blanc, bandeau navy à filet doré, piliers, avatars.

export const LOGO = "/logo-bct-blanc.png";

export function Pillars() {
  return (
    <span className="bct-pillars" aria-hidden="true">
      <span /><span /><span /><span />
    </span>
  );
}

export function Masthead() {
  return (
    <header className="bct-masthead">
      <div className="bct-masthead-row">
        <div className="bct-masthead-left">
          <div className="bct-masthead-crest">
            <img src={LOGO} alt="Emblème de la Banque Centrale de Tunisie" />
          </div>
          <div className="bct-masthead-text">
            <div className="bct-eyebrow">Banque Centrale de Tunisie</div>
            <h1 className="bct-title">
              Assistant Réglementaire des Changes <Pillars />
            </h1>
          </div>
        </div>
        <div className="bct-masthead-meta">
          <div className="bct-masthead-meta-label">Réglementation des changes</div>
          <div className="bct-masthead-meta-value">1975 — 2024</div>
        </div>
      </div>
    </header>
  );
}

// Initiale de l'utilisateur dans un cercle navy cerclé d'or
export function UserAvatar({ name }) {
  const letter = (name || "U").charAt(0).toUpperCase();
  return (
    <svg className="bct-bubble-avatar" viewBox="0 0 64 64" aria-hidden="true">
      <circle cx="32" cy="32" r="30" fill="#0B2545" stroke="#9C7A35" strokeWidth="3" />
      <text x="32" y="42" fontFamily="Georgia, serif" fontSize="26" fontWeight="700"
            fill="#F7F5F0" textAnchor="middle">{letter}</text>
    </svg>
  );
}

// Fronton institutionnel (colonnes) sur fond or
export function AssistantAvatar() {
  return (
    <svg className="bct-bubble-avatar" viewBox="0 0 64 64" aria-hidden="true">
      <circle cx="32" cy="32" r="30" fill="#9C7A35" />
      <circle cx="32" cy="32" r="30" fill="none" stroke="#0B2545" strokeWidth="2" />
      <polygon points="16,24 32,13 48,24" fill="#0B2545" />
      <rect x="16" y="24" width="32" height="3" fill="#0B2545" />
      <rect x="19" y="27" width="4" height="15" fill="#0B2545" />
      <rect x="30" y="27" width="4" height="15" fill="#0B2545" />
      <rect x="41" y="27" width="4" height="15" fill="#0B2545" />
      <rect x="15" y="42" width="34" height="4" fill="#0B2545" />
    </svg>
  );
}
