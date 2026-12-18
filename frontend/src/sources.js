// Présentation des sources renvoyées par l'API : { type, number, article, extrait }

const LIBELLES = { loi: "Loi", decret: "Décret", circulaire: "Circulaire", code: "Code", arrete: "Arrêté" };

export function sourceTitle(source) {
  const type = LIBELLES[source.type] ?? (source.type ? capitalize(source.type) : "Texte");
  const numero = source.number ? ` n° ${source.number}` : "";
  return `${type}${numero}`;
}

// Plusieurs passages d'un même article ne sont affichés qu'une fois
export function uniqueSources(sources = []) {
  const vus = new Set();
  return sources.filter((s) => {
    const cle = `${s.type}|${s.number}|${s.article}`;
    if (vus.has(cle)) return false;
    vus.add(cle);
    return true;
  });
}

function capitalize(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
