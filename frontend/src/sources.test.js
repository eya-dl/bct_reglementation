import { describe, expect, it } from "vitest";
import { errorMessage } from "./api.js";
import { sourceTitle, uniqueSources } from "./sources.js";

describe("sourceTitle", () => {
  it("affiche le type de texte et son numéro", () => {
    expect(sourceTitle({ type: "circulaire", number: "94-14" })).toBe("Circulaire n° 94-14");
    expect(sourceTitle({ type: "decret", number: "77-608" })).toBe("Décret n° 77-608");
  });

  it("reste lisible sans métadonnées", () => {
    expect(sourceTitle({})).toBe("Texte");
    expect(sourceTitle({ type: "note" })).toBe("Note");
  });
});

describe("uniqueSources", () => {
  it("ne garde qu'un passage par article", () => {
    const a = { type: "loi", number: "76-18", article: "Article 1", extrait: "a" };
    const b = { ...a, extrait: "b" };
    const c = { ...a, article: "Article 2" };
    expect(uniqueSources([a, b, c])).toEqual([a, c]);
  });
});

describe("errorMessage", () => {
  it("lit le message d'erreur de FastAPI", () => {
    expect(errorMessage({ detail: "Session absente ou expirée." })).toBe("Session absente ou expirée.");
    expect(errorMessage({ detail: [{ msg: "champ requis" }, { msg: "trop long" }] })).toBe("champ requis ; trop long");
    expect(errorMessage(null)).toMatch(/ne répond pas/);
  });
});
