from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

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
    requirements: str
    code: str
    tests: str
    review: str
    history: List[str]

# -------------------------
# 3. Agents
# -------------------------
def requirements_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content="Tu es un analyste logiciel."),
        HumanMessage(content=f"""
Transforme cet objectif en spécifications claires avec critères d’acceptation.
Objectif : {state['goal']}
""")
    ]

    response = llm.invoke(messages)
    state["requirements"] = response.content
    state["history"].append("Specs définies")
    return state


def dev_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content="Tu es un développeur Python senior."),
        HumanMessage(content=f"""
Écris uniquement le code Python demandé.
Spécifications :
{state['requirements']}
""")
    ]

    response = llm.invoke(messages)
    state["code"] = response.content
    state["history"].append("Code généré")
    return state


def test_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content="Tu es un expert en tests unitaires Python."),
        HumanMessage(content=f"""
Génère des tests unitaires pytest pour ce code :
{state['code']}
""")
    ]

    response = llm.invoke(messages)
    state["tests"] = response.content
    state["history"].append("Tests générés")
    return state


def review_agent(state: ProjectState) -> ProjectState:
    messages = [
        SystemMessage(content="Tu es un reviewer de code strict."),
        HumanMessage(content=f"""
Fais une revue critique du code et des tests suivants.

CODE :
{state['code']}

TESTS :
{state['tests']}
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
workflow.add_node("review", review_agent)

workflow.set_entry_point("requirements")

workflow.add_edge("requirements", "dev")
workflow.add_edge("dev", "tests")
workflow.add_edge("tests", "review")
workflow.add_edge("review", END)

app = workflow.compile()

# -------------------------
# 5. Exécution
# -------------------------
initial_state: ProjectState = {
    "goal": "Écrire une fonction Python qui calcule la factorielle",
    "requirements": "",
    "code": "",
    "tests": "",
    "review": "",
    "history": []
}

final_state = app.invoke(initial_state)

print("\n===== HISTORIQUE =====")
for h in final_state["history"]:
    print("-", h)

print("\n===== SPECIFICATIONS =====")
print(final_state["requirements"])

print("\n===== CODE =====")
print(final_state["code"])

print("\n===== TESTS =====")
print(final_state["tests"])

print("\n===== REVIEW =====")
print(final_state["review"])
