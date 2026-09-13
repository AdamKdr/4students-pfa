from flask import Flask, request, jsonify, render_template
import urllib.request
import urllib.error
import json
import io
import os

from dotenv import load_dotenv

# Charge les variables définies dans .env (non versionné)
load_dotenv()

app = Flask(__name__)

# ─── Clé API Groq ────────────────────────────────────────────────────────────
# La clé est lue depuis l'environnement — ne JAMAIS l'écrire en clair ici.
# Copiez .env.example vers .env et renseignez GROQ_API_KEY.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# ─── Appel API ───────────────────────────────────────────────────────────────
def call_ai(prompt, history=None, retries=3):
    if not GROQ_API_KEY:
        # Échec explicite plutôt qu'un 401 opaque côté API
        raise RuntimeError(
            "GROQ_API_KEY n'est pas défini. Copiez .env.example vers .env "
            "et renseignez votre clé Groq."
        )

    messages = []
    messages.append({"role": "system", "content": "Tu réponds toujours uniquement en français."})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": "llama-3.3-70b-versatile",
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7
    }).encode("utf-8")

    for attempt in range(retries):
        req = urllib.request.Request(
            GROQ_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            print(f"Erreur HTTP {e.code}: {body}")
            if e.code == 429 and attempt < retries - 1:
                import time
                wait = 3 * (attempt + 1)
                print(f"Rate limit — attente {wait}s avant retry {attempt + 2}/{retries}")
                time.sleep(wait)
                continue
            raise Exception(f"Erreur API {e.code}: {body}")
        except Exception as e:
            print(f"Erreur: {e}")
            raise

# ─── Prompts ─────────────────────────────────────────────────────────────────
LEVEL_INSTRUCTIONS = {
    "debutant": (
        "L'étudiant est débutant sur ce sujet. Utilise un langage clair et accessible, "
        "évite le jargon technique ou explique-le immédiatement quand tu l'utilises. "
        "Commence par les bases avant d'aller vers le complexe."
    ),
    "intermediaire": (
        "L'étudiant a des bases sur ce sujet. Utilise un vocabulaire universitaire précis, "
        "tu peux supposer qu'il connaît les concepts fondamentaux mais développe les nuances."
    ),
    "avance": (
        "L'étudiant maîtrise bien ce sujet. Utilise un vocabulaire technique rigoureux, "
        "inclus les nuances, les cas limites, les débats académiques si pertinents, "
        "et ne simplifie pas inutilement."
    )
}

def build_prompt(action, content, level="intermediaire"):
    level_instr = LEVEL_INSTRUCTIONS.get(level, LEVEL_INSTRUCTIONS["intermediaire"])
    # Language instruction still in prompt as reinforcement
    base = f"Réponds uniquement en français.\nNiveau de l'étudiant : {level_instr}\n\n"

    prompts = {

        # ── RÉSUMÉ ──────────────────────────────────────────────────────────
        "resume": base + f"""Tu es un assistant pédagogique expert. Crée un résumé structuré et clair.

Format attendu :
- Un titre principal (précis, pas générique)
- 4 à 6 points clés (commençant par •), chaque point doit être une phrase complète et informative
- Une phrase de conclusion qui synthétise l'essentiel

Règles :
- Ne répète pas le contenu mot pour mot, synthétise vraiment
- Chaque point clé doit apporter une information distincte
- Le résumé doit être autonome : quelqu'un qui ne connaît pas le sujet doit comprendre

Contenu à résumer :
{content}

Génère uniquement le résumé, sans introduction ni commentaire.""",

        # ── EXPLICATION ─────────────────────────────────────────────────────
        "expliquer": base + f"""Tu es un professeur expert, pédagogue et rigoureux. Tu dois produire une explication longue, exhaustive et de haute qualité (minimum 800 mots).

Suis cette structure obligatoire :

1. INTRODUCTION
   Pose le contexte du concept. Pourquoi est-il important ? Dans quel domaine s'inscrit-il ? Quelles questions cherche-t-il à répondre ?

2. DÉFINITION ET CONCEPTS CLÉS
   Définis précisément le concept principal et tous les termes techniques associés. Ne suppose rien de connu, même au niveau avancé.

3. MÉCANISMES ET FONCTIONNEMENT
   Explique comment ça fonctionne en détail. Décompose les étapes, les processus, les relations de cause à effet. Utilise une progression logique du simple vers le complexe.

4. EXEMPLE CONCRET OU ANALOGIE (uniquement si cela aide vraiment la compréhension)
   Si le sujet s'y prête, illustre avec un exemple du monde réel ou une analogie pertinente. Explique explicitement en quoi l'exemple éclaire le concept.

5. POINTS IMPORTANTS ET NUANCES
   Mentionne les cas particuliers, les erreurs communes, les limites du concept, les distinctions importantes à ne pas confondre.

6. APPLICATIONS ET PERTINENCE
   Où et comment ce concept est-il utilisé en pratique ? Pourquoi est-il utile de le maîtriser ?

7. EN RÉSUMÉ
   Synthèse en 4-5 phrases qui capture l'essentiel de ce qu'il faut retenir.

Règles absolues :
- Ne saute aucune section
- Chaque section doit être développée avec au moins 2-3 paragraphes substantiels
- Utilise des titres clairs pour chaque section
- Sois précis, informatif et pédagogique à chaque ligne
- Adapte la profondeur au niveau indiqué

Contenu à expliquer :
{content}""",

        # ── QUIZ ────────────────────────────────────────────────────────────
        "quiz": f"""Tu es un professeur expert qui crée des évaluations sur mesure. Génère un quiz de 10 questions à choix multiples adapté au niveau indiqué.

NIVEAU : {level}

{
"INSTRUCTIONS POUR NIVEAU DÉBUTANT : Tu t'adresses à quelqu'un qui découvre ce sujet."
" Les 10 questions doivent tester la compréhension des définitions, des concepts de base et des faits fondamentaux."
" Questions types : Qu'est-ce que X ? Quel est le rôle de X ? Parmi ces éléments, lequel appartient à X ?"
" Les options incorrectes doivent être clairement différentes mais pas absurdes."
" Utilise un vocabulaire simple dans les questions et les réponses."
if level == "debutant" else
"INSTRUCTIONS POUR NIVEAU INTERMÉDIAIRE : Tu t'adresses à un étudiant universitaire qui connaît les bases."
" Répartition : 2 questions de rappel, 5 questions de compréhension et d'application, 3 questions d'analyse."
" Questions types : Comment fonctionne X ? Pourquoi X entraîne-t-il Y ? Dans quel cas utilise-t-on X plutôt que Z ?"
" Les options incorrectes doivent être subtiles — des erreurs plausibles qu'un étudiant moyen pourrait faire."
" Inclus au moins 2 questions qui nécessitent de relier deux concepts entre eux."
if level == "intermediaire" else
"INSTRUCTIONS POUR NIVEAU AVANCÉ : Tu t'adresses à quelqu'un qui maîtrise bien le sujet."
" Les 10 questions doivent tester l'analyse critique, les nuances, les cas limites et la synthèse."
" Questions types : Quelle est la limite de X dans le contexte Y ? En quoi X diffère-t-il fondamentalement de Z ? Qu'implique X sur le plan de Y ?"
" Les 4 options doivent toutes être plausibles — seule une analyse fine permet de distinguer la bonne réponse."
" Inclus des questions sur des cas particuliers, des exceptions, et des implications non évidentes."
" Aucune question ne doit pouvoir être répondue par simple mémorisation."
}

Format STRICT pour chaque question (respecte-le à la lettre) :

Q[N]. [Question]
A) [Option A]
B) [Option B]
C) [Option C]
D) [Option D]
Bonne réponse : [Lettre seule, ex: B]

Règles supplémentaires :
- Couvre des aspects DIFFÉRENTS du contenu, pas plusieurs questions sur le même point
- La bonne réponse ne doit pas toujours être la plus longue ni toujours la même lettre
- N'ajoute aucun commentaire ou explication après la lettre de la bonne réponse
- Les questions doivent être formulées de façon positive et précise

Contenu :
{content}

Génère exactement 10 questions.""",

        # ── FLASHCARDS ──────────────────────────────────────────────────────
        "flashcards": base + f"""Tu es un expert en mémorisation et en apprentissage actif. Crée 10 flashcards de haute qualité.

Format STRICT :

CARTE 1
RECTO : [Question ou terme — formulé pour forcer le rappel actif, jamais trop évident]
VERSO : [Réponse complète et précise — 1 à 3 phrases mémorisables]
---
CARTE 2
RECTO : ...
VERSO : ...
---

Règles de qualité :
- Le RECTO doit être une vraie question ou un vrai défi cognitif, pas juste un mot isolé
- Le VERSO doit être une réponse complète (1 à 3 phrases), pas un mot isolé
- Couvre les DIFFÉRENTS aspects du contenu : définitions, mécanismes, applications, distinctions
- Varie les types de questions : définition, fonctionnement, différence entre X et Y, dans quel cas, pourquoi
- Évite les questions trop similaires entre elles
- Les 10 cartes doivent couvrir l'essentiel du contenu de façon équilibrée

Contenu :
{content}

Crée exactement 10 flashcards en respectant le format ci-dessus à la lettre.""",

        # ── PLANS ───────────────────────────────────────────────────────────
        "plan_1": base + f"""Tu es un coach pédagogique expert. Crée un plan de révision intensif sur 1 jour.

MATIN (09h00 - 12h00)
• Objectif : [ce qu'on doit maîtriser]
• Activités : [détail des activités et méthodes]
• Méthode recommandée : [technique d'apprentissage spécifique]

APRÈS-MIDI (14h00 - 17h00)
• Objectif : ...
• Activités : ...
• Méthode recommandée : ...

SOIR (19h00 - 21h00)
• Objectif : ...
• Activités : ...
• Méthode recommandée : ...

CONSEILS POUR RÉVISER EN 1 JOUR :
• [5 conseils spécifiques et actionnables]

Contenu à réviser :
{content}""",

        "plan_3": base + f"""Tu es un coach pédagogique expert. Crée un plan de révision structuré sur 3 jours.

JOUR 1 - [Titre thématique]
• Objectif du jour : ...
• Matin : [activité + durée]
• Après-midi : [activité + durée]
• Soir : [révision légère + durée]
• Méthode recommandée : ...

[Répéter pour JOUR 2 et JOUR 3 avec une progression logique]

CONSEILS GÉNÉRAUX :
• [4 conseils adaptés à une révision sur 3 jours]

Contenu :
{content}""",

        "plan_7": base + f"""Tu es un coach pédagogique expert. Crée un plan de révision progressif sur 7 jours.

JOUR 1 - [Titre thématique]
• Objectif du jour : ...
• Activités : [détaillées avec durées]
• Méthode : ...

[Répéter pour chaque jour avec une montée en difficulté progressive]
[Jour 6 = révision générale, Jour 7 = test final et consolidation]

CONSEILS GÉNÉRAUX :
• [4 conseils pour tenir 7 jours de révision]

Contenu :
{content}""",

        "plan_15": base + f"""Tu es un coach pédagogique expert. Crée un plan de révision complet sur 15 jours.

SEMAINE 1 (Jours 1-5) : Découverte et compréhension
JOUR 1 - [Titre]
• Objectif : ...
• Activités : ...

[Continuer pour chaque jour]

SEMAINE 2 (Jours 6-10) : Approfondissement et pratique
[...]

SEMAINE 3 (Jours 11-15) : Consolidation et évaluation
[...]

CONSEILS POUR 15 JOURS :
• [5 conseils pour maintenir la motivation et l'efficacité]

Contenu :
{content}"""
    }
    return prompts.get(action, "")

ACTION_LABELS = {
    "resume": "Résumé",
    "expliquer": "Explication",
    "quiz": "Quiz",
    "flashcards": "Flashcards",
    "plan_1": "Plan de révision — 1 jour",
    "plan_3": "Plan de révision — 3 jours",
    "plan_7": "Plan de révision — 7 jours",
    "plan_15": "Plan de révision — 15 jours",
}

# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json()
    content = data.get("content", "").strip()
    action = data.get("action", "resume")
    level = data.get("level", "intermediaire")
    if not content:
        return jsonify({"error": "Veuillez saisir du contenu."}), 400
    if action not in ACTION_LABELS:
        return jsonify({"error": "Action non reconnue."}), 400

    prompt = build_prompt(action, content, level)

    try:
        result = call_ai(prompt)
        return jsonify({
            "result": result,
            "action_label": ACTION_LABELS.get(action, action)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "").strip()
    history = data.get("history", [])
    context = data.get("context", "")
    if not message:
        return jsonify({"error": "Message vide."}), 400

    system_prompt = (
        f"Tu es un tuteur pédagogique expert et bienveillant. "
        f"Réponds toujours de façon complète, structurée et précise. "
        f"Adapte ton niveau de langage à l'étudiant. "
    )
    if context:
        system_prompt += (
            f"\n\nVoici le contenu que l'étudiant est en train de réviser :\n{context}\n\n"
            f"Base tes réponses sur ce contenu. Si la question dépasse ce contenu, "
            f"réponds quand même en précisant que tu vas au-delà du document."
        )

    # Pass history without system (call_ai adds the lang system message automatically)
    try:
        result = call_ai(message, history=history)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "Aucun fichier reçu."}), 400

    all_contents = []

    for file in files:
        filename = file.filename.lower()
        try:
            if filename.endswith(".txt"):
                content = file.read().decode("utf-8", errors="ignore")

            elif filename.endswith(".pdf"):
                try:
                    import pypdf
                    reader = pypdf.PdfReader(io.BytesIO(file.read()))
                    content = "\n".join(page.extract_text() or "" for page in reader.pages)
                except ImportError:
                    return jsonify({"error": "pypdf non installé. Lancez : pip install pypdf"}), 500

            elif filename.endswith(".docx"):
                try:
                    import docx
                    doc = docx.Document(io.BytesIO(file.read()))
                    content = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
                except ImportError:
                    return jsonify({"error": "python-docx non installé. Lancez : pip install python-docx"}), 500
            else:
                continue

            content = content.strip()
            if content:
                all_contents.append(f"--- {file.filename} ---\n{content}")

        except Exception as e:
            return jsonify({"error": f"Erreur lecture {file.filename} : {str(e)}"}), 500

    if not all_contents:
        return jsonify({"error": "Aucun contenu lisible trouvé dans les fichiers."}), 400

    combined = "\n\n".join(all_contents)
    return jsonify({
        "content": combined[:8000],
        "file_count": len(all_contents)
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)