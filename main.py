from typing import TypedDict, List
from langgraph.graph import StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import subprocess, os, sys, tempfile, shutil

load_dotenv()

# -------------------------
# 1. LLM Gemini
# -------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    temperature=0
)

# -------------------------
# 2. State global
# -------------------------
class ProjectState(TypedDict):
    goal: str
    language: str
    requirements: str
    code: str
    tests: str
    review: str
    execution_logs: str
    history: List[str]

MAX_ITERATIONS = 20

# -------------------------
# 3. Agents
# -------------------------
def requirements_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content="Tu es un analyste logiciel expert."),
        HumanMessage(content=f"""
Transforme cet objectif en spécifications claires avec critères d’acceptation.
Objectif : {state['goal']}
Langage : {state['language']}
""")
    ]
    response = llm.invoke(messages)
    state["requirements"] = response.content
    state["history"].append("Spécifications produites")
    return state

def dev_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content=f"Tu es un développeur expert en {state['language']}."),
        HumanMessage(content=f"""
Écris uniquement le code {state['language']} demandé selon les spécifications suivantes.
Spécifications :
{state['requirements']}
Le code doit être complet et exécutable.
""")
    ]
    response = llm.invoke(messages)
    state["code"] = response.content
    state["history"].append("Code généré")
    return state

def test_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content=f"Tu es un expert en tests pour {state['language']}."),
        HumanMessage(content=f"""
Génère des tests unitaires complets pour le code suivant :
{state['code']}
Le code doit pouvoir s'exécuter directement avec un outil standard de test.
""")
    ]
    response = llm.invoke(messages)
    state["tests"] = response.content
    state["history"].append("Tests générés")
    return state

def environment_agent(state: ProjectState) -> ProjectState:
    """
    Vérifie et installe les dépendances nécessaires pour exécuter le code/tests.
    """
    try:
        required_packages = ["pytest", "Flask", "Flask-Testing"]
        for pkg in required_packages:
            try:
                __import__(pkg)
            except ImportError:
                print(f"[ENV] Installation du package manquant : {pkg}")
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", pkg],
                    check=True
                )
        state["history"].append("Environnement préparé et dépendances installées")
    except Exception as e:
        state["execution_logs"] += f"\n[ENV ERROR] {str(e)}"
    return state

def execution_agent(state: ProjectState) -> ProjectState:
    """
    Exécute le code et les tests dans un environnement isolé.
    Normalise les contenus pour éviter les erreurs d'écriture.
    """
    import os, tempfile, shutil, subprocess, sys

    def normalize_to_str(value):
        """Convertit tout contenu en string, aplati les listes imbriquées."""
        if isinstance(value, list):
            return "\n".join(str(v) if not isinstance(v, list) else "\n".join(map(str, v)) for v in value)
        return str(value)

    tmp_dir = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(tmp_dir, "app"), exist_ok=True)
        os.makedirs(os.path.join(tmp_dir, "tests"), exist_ok=True)

        code_file = os.path.join(tmp_dir, "app/main.py")
        tests_file = os.path.join(tmp_dir, "tests/test_code.py")

        # Écrire le code et les tests
        with open(code_file, "w") as f:
            f.write(normalize_to_str(state["code"]))

        with open(tests_file, "w") as f:
            f.write(normalize_to_str(state["tests"]))

        # Vérifier et installer l'environnement avant d'exécuter
        environment_agent(state)

        # Exécuter pytest
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short"],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=60
        )
        state["execution_logs"] = normalize_to_str(result.stdout) + "\n" + normalize_to_str(result.stderr)

    except Exception as e:
        state["execution_logs"] = normalize_to_str(e)
    finally:
        shutil.rmtree(tmp_dir)

    state["history"].append("Tests exécutés")
    return state


def review_agent(state: ProjectState) -> ProjectState:
    """
    Analyse les logs et renvoie un verdict. Peut demander de regénérer code/tests.
    """
    messages = [
        SystemMessage(content="Tu es un reviewer strict et expert."),
        HumanMessage(content=f"""
Voici le code et les tests ainsi que le log d'exécution :
CODE :
{state['code']}

TESTS :
{state['tests']}

LOG D'EXECUTION :
{state.get('execution_logs', '')}

Analyse et indique :
- Si le code fonctionne correctement et SANS QUELCONQUE ERREUR.
- Si oui, confirme STATUS: PASS.
- Si non, précise ce qui doit être corrigé et demande de regénérer le code/tests si nécessaire.
""")
    ]
    response = llm.invoke(messages)
    state["review"] = response.content
    state["history"].append("Revue effectuée")
    return state

# -------------------------
# 4. Workflow LangGraph
# -------------------------
workflow = StateGraph(ProjectState)
workflow.add_node("requirements", requirements_agent)
workflow.add_node("dev", dev_agent)
workflow.add_node("tests", test_agent)
workflow.add_node("execute", execution_agent)
workflow.add_node("review", review_agent)

workflow.set_entry_point("requirements")
workflow.add_edge("requirements", "dev")
workflow.add_edge("dev", "tests")
workflow.add_edge("tests", "execute")
workflow.add_edge("execute", "review")

# Boucle review/retry
def workflow_with_retries(state: ProjectState) -> ProjectState:
    iteration = 0
    while iteration < MAX_ITERATIONS:
        app = workflow.compile()
        state = app.invoke(state)
        if "STATUS: PASS" in state["review"]:
            break
        iteration += 1
        # Les agents peuvent regénérer code/tests si review demande
        dev_agent(state)
        test_agent(state)
    return state

# -------------------------
# 5. Exécution
# -------------------------
initial_state: ProjectState = {
    "goal": "Créer une API REST qui gère la factorielle d’un entier (fonction calculate_factorial)",
    "language": "python",
    "requirements": "",
    "code": "",
    "tests": "",
    "review": "",
    "execution_logs": "",
    "history": []
}

final_state = workflow_with_retries(initial_state)

print("\n===== HISTORIQUE =====")
for h in final_state["history"]:
    print("-", h)

print("\n===== SPECIFICATIONS =====")
print(final_state["requirements"])

print("\n===== CODE =====")
print(final_state["code"])

print("\n===== TESTS =====")
print(final_state["tests"])

print("\n===== LOGS EXECUTION =====")
print(final_state["execution_logs"])

print("\n===== REVIEW FINALE =====")
print(final_state["review"])
