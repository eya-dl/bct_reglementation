"""
record_demo.py — Enregistre la vidéo de démonstration de l'Assistant Réglementaire BCT.

Prérequis :
  - l'application tourne :  streamlit run streamlit.py   (http://localhost:8501)
  - pip install playwright imageio-ffmpeg   (utilise Microsoft Edge déjà installé)
  - Windows avec la voix française "Microsoft Hortense" (voix off générée en local)

Usage :  python demo/record_demo.py
Sortie : demo/output/demo_bct.mp4
"""

import json
import base64
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT    = Path(__file__).resolve().parent
OUT     = ROOT / "output"
WORK    = OUT / "_work"
APP_URL = "http://localhost:8501"
W, H    = 1280, 720
FFMPEG  = imageio_ffmpeg.get_ffmpeg_exe()
WAIT_SPEED = 6          # accélération des temps d'attente du LLM dans la vidéo

# ─── Narration des diapositives (n° de slide, texte voix off) ────────────────
SLIDES = [
    (1, "Voici l'Assistant Réglementaire des Changes de la Banque Centrale de Tunisie : "
        "un assistant conversationnel qui répond aux questions sur la réglementation des changes, "
        "en s'appuyant uniquement sur le corpus officiel, et en citant ses sources."),
    (2, "Le point de départ : un corpus de trois cent trente-neuf pages, couvrant près de cinquante ans de textes, "
        "de mille neuf cent soixante-quinze à deux mille vingt-quatre. Lois, décrets, circulaires et avis se complètent "
        "et se modifient. Trouver la bonne réponse, avec le bon article, prend du temps."),
    (3, "Le document est d'abord converti en Markdown avec Docling, nettoyé, puis découpé article par article, "
        "avec le type et le numéro de chaque texte. La recherche est hybride : un moteur lexical BM25, "
        "et des embeddings sémantiques b g e m 3 dans ChromaDB. Les deux classements sont fusionnés, "
        "puis un modèle de reranking retient les cinq passages les plus pertinents."),
    (4, "Au-dessus de cette recherche, un pipeline agentique orchestré par LangGraph. "
        "Il identifie l'intention, décompose les questions complexes en sous-questions, reformule la requête, "
        "puis génère une réponse. Deux contrôles vérifient que la réponse est fondée sur les textes et qu'elle répond "
        "bien à la question. Sinon, le système relance la recherche ou replanifie, automatiquement."),
    (5, "Passons maintenant à la démonstration."),
]
OUTRO = (6, "En résumé : une recherche hybride, des agents qui vérifient et corrigent leurs réponses, "
            "et des réponses claires, en français, avec les textes et les articles cités. Merci de votre attention.")

# ─── Scénario de la démo live ─────────────────────────────────────────────────
DEMO = [
    {"say": "Voici l'interface. On renseigne d'abord son nom dans le panneau latéral.",
     "caption": "Interface Streamlit — identité visuelle BCT", "action": "name", "value": "Eya"},
    {"say": "Une simple salutation est reconnue par le routeur d'intention, sans lancer de recherche.",
     "caption": "Routeur d'intention : salutation", "action": "ask", "value": "Bonjour !"},
    {"say": "Posons maintenant une question réglementaire précise, sur le rapatriement des recettes d'exportation.",
     "caption": "Question réglementaire",
     "action": "ask", "value": "Quel est le délai de rapatriement des recettes d'exportation ?"},
    {"say": "La réponse cite les textes. En ouvrant les sources, on retrouve chaque passage utilisé, avec le numéro du texte et l'article.",
     "caption": "Sources citées : texte, numéro, article", "action": "sources"},
    {"say": "Une question en deux parties est décomposée en sous-questions, traitées séparément, puis regroupées dans une seule réponse.",
     "caption": "Décomposition en sous-questions",
     "action": "ask",
     "value": "Quel est le montant de l'allocation touristique et quelles sont les conditions pour l'obtenir ?"},
    {"say": "L'assistant garde le contexte de la conversation : on peut poser une question de suivi.",
     "caption": "Contextualisation : question de suivi",
     "action": "ask", "value": "Et pour un mineur ?"},
    {"say": "Enfin, une question hors du périmètre de la réglementation des changes est poliment refusée.",
     "caption": "Question hors périmètre",
     "action": "ask", "value": "Quelle est la recette du couscous ?"},
]


# ══════════════════════════════════════════════════════════════════════════════
def tts(text: str, wav: Path) -> float:
    """Voix off locale via Windows SAPI (voix Hortense). Retourne la durée (s)."""
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$s.SelectVoice('Microsoft Hortense Desktop');$s.Rate=0;"
        f"$s.SetOutputToWaveFile('{wav}');"
        f"$s.Speak([System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{base64.b64encode(text.encode()).decode()}')));"
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return probe(wav)


def probe(path: Path) -> float:
    r = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True, encoding="utf-8", errors="ignore")
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            h, m, s = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(f"durée introuvable : {path}")


def ff(*args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *map(str, args)], check=True)


# ─── Diapositives ─────────────────────────────────────────────────────────────
def record_slide(browser, n: int, text: str, idx: str) -> Path:
    wav = WORK / f"slide{idx}.wav"
    dur = tts(text, wav) + 1.2
    logo = "data:image/jpeg;base64," + base64.b64encode((ROOT.parent / "logo.jpg").read_bytes()).decode()
    html = (ROOT / "slides.html").as_uri() + f"?s={n}"
    ctx = browser.new_context(viewport={"width": W, "height": H},
                              record_video_dir=str(WORK / f"v{idx}"), record_video_size={"width": W, "height": H})
    page = ctx.new_page()
    t0 = time.perf_counter()
    page.goto(html)
    page.evaluate("l => { const i=document.getElementById('logo'); if(i) i.src=l; }", logo)
    lead = time.perf_counter() - t0
    page.wait_for_timeout(int(dur * 1000))
    video = Path(page.video.path())
    ctx.close()
    seg = WORK / f"seg_{idx}.mp4"
    ff("-ss", f"{lead:.2f}", "-i", video, "-i", wav, "-t", f"{dur:.2f}",
       "-map", "0:v", "-map", "1:a", "-af", "apad",
       "-vf", f"scale={W}:{H},fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2", seg)
    return seg


# ─── Démo live ────────────────────────────────────────────────────────────────
CAPTION_JS = """
(t) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div'); el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:50%;bottom:92px;transform:translateX(-50%);z-index:99999;'
      + 'background:rgba(11,37,69,.94);color:#F7F5F0;border-left:4px solid #C9A85C;padding:10px 22px;'
      + 'font:600 18px Segoe UI,Arial;border-radius:6px;box-shadow:0 8px 24px rgba(0,0,0,.25);transition:opacity .4s';
    document.body.appendChild(el);
  }
  el.textContent = t; el.style.opacity = t ? 1 : 0;
}
"""


def record_live(browser):
    ctx = browser.new_context(viewport={"width": W, "height": H},
                              record_video_dir=str(WORK / "vlive"), record_video_size={"width": W, "height": H})
    page = ctx.new_page()
    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0
    events, waits = [], []          # events: (t, wav, dur) ; waits: (start, end) à accélérer

    # voix off générées avant l'enregistrement (évite les temps morts)
    voices = []
    for i, step in enumerate(DEMO):
        wav = WORK / f"live{i}.wav"
        voices.append((wav, tts(step["say"], wav)))

    page.goto(APP_URL)
    page.wait_for_selector("textarea", timeout=600_000)   # chargement des modèles au 1er accès
    page.wait_for_timeout(1500)
    start = now()                                           # début utile de la vidéo

    for i, step in enumerate(DEMO):
        wav, dur = voices[i]
        page.evaluate(CAPTION_JS, step["caption"])
        events.append((now(), wav, dur))
        t_say = now()

        if step["action"] == "name":
            box = page.get_by_label("Votre nom")
            box.click(); box.type(step["value"], delay=120); box.press("Enter")
        elif step["action"] == "ask":
            page.wait_for_timeout(int(min(dur, 4) * 1000))
            ta = page.locator("textarea").first
            ta.click(); ta.type(step["value"], delay=45); ta.press("Enter")
            # La réponse est terminée quand le cercle de recherche apparaît puis disparaît.
            page.wait_for_selector(".bct-search-box", timeout=30_000)
            page.wait_for_timeout(1500)
            w0 = now()
            page.wait_for_selector(".bct-search-box", state="detached", timeout=400_000)
            w1 = now()
            if w1 - w0 > 3:
                waits.append((w0 + 1, w1 - 1))
            page.wait_for_timeout(800)
            last = page.locator("[class*='st-key-bcta-']").last
            last.scroll_into_view_if_needed()
            page.mouse.wheel(0, 2000)
            page.wait_for_timeout(4500)
        elif step["action"] == "sources":
            exp = page.locator("[data-testid='stExpander'] summary").last
            exp.scroll_into_view_if_needed(); page.wait_for_timeout(600)
            exp.click(); page.wait_for_timeout(1000)
            for _ in range(4):
                page.mouse.wheel(0, 260); page.wait_for_timeout(1100)
        # laisse la voix off se terminer
        rest = dur + 0.8 - (now() - t_say)
        if rest > 0 and step["action"] != "ask":
            page.wait_for_timeout(int(rest * 1000))

    page.evaluate(CAPTION_JS, "")
    page.wait_for_timeout(2500)
    end = now()
    video = Path(page.video.path())
    ctx.close()
    return video, start, end, events, waits


def build_live_segment(video, start, end, events, waits) -> Path:
    """Coupe la vidéo, accélère les attentes du LLM, puis place la voix off."""
    # 1) découpage en morceaux normaux / accélérés
    pieces, cur = [], start
    for a, b in waits:
        if b <= cur:
            continue
        if a > cur:
            pieces.append((cur, a, 1))
        pieces.append((max(a, cur), b, WAIT_SPEED))
        cur = b
    pieces.append((cur, end, 1))

    def remap(t):
        out = 0.0
        for a, b, sp in pieces:
            if t <= a: break
            out += (min(t, b) - a) / sp
        return out

    parts, labels = [], []
    for k, (a, b, sp) in enumerate(pieces):
        parts.append(f"[0:v]trim={a:.3f}:{b:.3f},setpts=(PTS-STARTPTS)/{sp}[p{k}]")
        labels.append(f"[p{k}]")
    vf = ";".join(parts) + f";{''.join(labels)}concat=n={len(pieces)}:v=1:a=0,scale={W}:{H},fps=30[v]"

    # 2) voix off positionnées (sans chevauchement)
    inputs, afs, t_free = [], [], 0.0
    for j, (t, wav, dur) in enumerate(events):
        at = max(remap(t), t_free)
        t_free = at + dur + 0.3
        inputs += ["-i", wav]
        afs.append(f"[{j+1}:a]aresample=44100,adelay={int(at*1000)}|{int(at*1000)}[a{j}]")
    total = remap(end)
    af = ";".join(afs) + f";{''.join(f'[a{j}]' for j in range(len(events)))}amix=inputs={len(events)}:normalize=0,apad,atrim=0:{total:.2f}[a]"

    seg = WORK / "seg_live.mp4"
    ff("-i", video, *inputs, "-filter_complex", vf + ";" + af, "-map", "[v]", "-map", "[a]",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", seg)
    return seg


# ══════════════════════════════════════════════════════════════════════════════
def main():
    WORK.mkdir(parents=True, exist_ok=True)
    segs = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        for i, (n, text) in enumerate(SLIDES):
            print(f"🎬 Diapositive {n}")
            segs.append(record_slide(browser, n, text, f"{i:02d}"))
        print("🎬 Démo live (le LLM peut prendre un moment)…")
        video, start, end, events, waits = record_live(browser)
        json.dump({"start": start, "end": end, "waits": waits}, open(WORK / "live.json", "w"))
        segs.append(build_live_segment(video, start, end, events, waits))
        print("🎬 Conclusion")
        segs.append(record_slide(browser, OUTRO[0], OUTRO[1], "99"))
        browser.close()

    lst = WORK / "concat.txt"
    lst.write_text("".join(f"file '{s.as_posix()}'\n" for s in segs), encoding="utf-8")
    final = OUT / "demo_bct.mp4"
    ff("-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-movflags", "+faststart", final)
    print(f"✅ Vidéo : {final}  ({probe(final):.0f} s)")


if __name__ == "__main__":
    main()
