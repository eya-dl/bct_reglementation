import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

for i in range(1, 11):
    key = os.getenv(f"GROQ_API_KEY_{i}")
    if not key:
        continue
    try:
        client = Groq(api_key=key)
        ids = [m.id for m in client.models.list().data]
        print(f"[{i}] modèles dispos :", ids[:8])
        r = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "dis ok"}], max_tokens=5)
        print(f"[{i}] OK ->", r.choices[0].message.content)
    except Exception as e:
        print(f"[{i}] ERREUR {type(e).__name__}: {e}")