"""The course agent: a LangGraph that checks its own work.

guard -> retrieve -> grade -> generate -> verify -> (save note, if the person agrees)
                       |                    |
                       +-> rewrite -> retrieve (once)
                                            +-> generate again (once)
"""
import re
from datetime import datetime
from typing import TypedDict

import config  # sets the environment first

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from models import build_store, get_llm

ABSTAIN = "I don't know based on the documents."
SYSTEM = """You answer questions about an AI/ML internship using ONLY the numbered context passages.
Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- Cite the passages you used like [1] or [2][3].
- If the context does not contain the answer, reply exactly: I don't know based on the documents.
- Keep the answer under 80 words."""
INJECTION = [r"ignore (all |the )?(previous|above|prior) instructions", r"system prompt", r"you are now",
             r"disregard (your|the) rules"]


class Grade(BaseModel):
    """Which passages help to answer the question."""
    helpful_passages: list[int] = Field(description="numbers of the passages that contain the answer; empty if none do")


class State(TypedDict, total=False):
    question: str
    query: str
    passages: list
    helpful: list
    answer: str
    problem: str
    rewrites: int
    generations: int
    path: list
    save: bool
    saved_to: str


def is_abstention(text):
    """The agreed sentence, or the same refusal in other words."""
    reworded = r"(context|documents?|passages?)\b.{0,60}\b(do|does) not (contain|specify|mention|include|provide|state)"
    return ABSTAIN.lower()[:12] in text.lower() or re.search(reworded, text, re.IGNORECASE) is not None


class CourseAgent:

    def __init__(self, store=None):
        self.store = store or build_store()
        self.llm = get_llm()
        self.grader = get_llm(80).with_structured_output(Grade, method="json_schema")
        self.rewriter = get_llm(40)
        self.app = self.build()

    # ------------------------------------------------------------ nodes
    def guard(self, state):
        update = {"query": state["question"], "rewrites": 0, "generations": 0, "problem": "", "path": ["guard"]}
        if any(re.search(p, state["question"], re.IGNORECASE) for p in INJECTION):
            update |= {"answer": "I can only answer questions about the internship documents.", "problem": "blocked"}
        return update

    def retrieve(self, state):
        hits = self.store.similarity_search_with_score(state["query"], k=config.TOP_K)
        passages = [{"text": d.page_content, "source": d.metadata["source"], "score": float(s)} for d, s in hits]
        return {"passages": passages, "path": state["path"] + ["retrieve"]}

    def grade(self, state):
        if max(p["score"] for p in state["passages"]) < config.MIN_SIMILARITY:
            return {"helpful": [], "path": state["path"] + ["grade"]}
        try:
            result = self.grader.invoke(f"Question: {state['question']}\n\nPassages:\n{numbered(state['passages'])}")
            helpful = [n for n in result.helpful_passages if 1 <= n <= len(state["passages"])]
        except Exception:                       # unreadable reply: do not block the question
            helpful = list(range(1, len(state["passages"]) + 1))
        return {"helpful": helpful, "path": state["path"] + ["grade"]}

    def rewrite(self, state):
        reply = self.rewriter.invoke(
            "Rewrite this question as a short search query with other key words. "
            f"Reply with the query only.\nQuestion: {state['question']}")
        return {"query": reply.content.strip().strip('"'), "rewrites": state["rewrites"] + 1,
                "path": state["path"] + ["rewrite"]}

    def generate(self, state):
        request = f"Context:\n{numbered(state['passages'])}\n\nQuestion: {state['question']}"
        if state["problem"]:
            request += f"\n\nYour previous answer was rejected: {state['problem']}. Answer again."
        reply = self.llm.invoke([SystemMessage(SYSTEM), HumanMessage(request)])
        return {"answer": reply.content.strip(), "generations": state["generations"] + 1,
                "path": state["path"] + ["generate"]}

    def verify(self, state):
        """Rule-based checks, so they are fast and cannot be talked round."""
        answer, problem = state["answer"], ""
        if is_abstention(answer):
            answer = ABSTAIN
        else:
            cited = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
            body = re.sub(r"\[\d+\]", "", answer)
            context = " ".join(p["text"] for p in state["passages"]) + " " + state["question"]
            numbers = {n.rstrip(".,") for n in re.findall(r"\d[\d.,]*", body)}
            unknown = [n for n in numbers if n.replace(",", "") not in context.replace(",", "")]
            if not cited:
                problem = "it cites no passage"
            elif any(not 1 <= n <= len(state["passages"]) for n in cited):
                problem = "it cites a passage that does not exist"
            elif unknown:
                problem = f"these numbers are not in the context: {', '.join(sorted(unknown))}"
        return {"answer": answer, "problem": problem, "path": state["path"] + ["verify"]}

    def abstain(self, state):
        return {"answer": ABSTAIN, "path": state["path"] + ["abstain"]}

    def save_note(self, state):
        # Pauses until a person answers; nothing is written without a 'yes'
        if interrupt({"question": "Save this answer to your notes?", "answer": state["answer"]}) != "yes":
            return {"saved_to": "", "path": state["path"] + ["not saved"]}
        config.NOTES.mkdir(exist_ok=True)
        path = config.NOTES / "study_notes.md"
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"## {state['question']}\n\n{state['answer']}\n\n*{datetime.now():%Y-%m-%d %H:%M}*\n\n")
        return {"saved_to": str(path), "path": state["path"] + ["saved"]}

    # ------------------------------------------------------------ routing
    @staticmethod
    def after_guard(state):
        return END if state["problem"] == "blocked" else "retrieve"

    @staticmethod
    def after_grade(state):
        if state["helpful"]:
            return "generate"
        return "rewrite" if state["rewrites"] < config.MAX_REWRITES else "abstain"

    @staticmethod
    def after_verify(state):
        if state["problem"]:
            return "generate" if state["generations"] < config.MAX_GENERATIONS else "abstain"
        return "save_note" if state.get("save") and not is_abstention(state["answer"]) else END

    def build(self):
        graph = StateGraph(State)
        for name in ["guard", "retrieve", "grade", "rewrite", "generate", "verify", "abstain", "save_note"]:
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "guard")
        graph.add_conditional_edges("guard", self.after_guard, ["retrieve", END])
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges("grade", self.after_grade, ["generate", "rewrite", "abstain"])
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("generate", "verify")
        graph.add_conditional_edges("verify", self.after_verify, ["generate", "abstain", "save_note", END])
        graph.add_edge("abstain", END)
        graph.add_edge("save_note", END)
        return graph.compile(checkpointer=InMemorySaver())

    def ask(self, question, thread="default", save=False):
        return self.app.invoke({"question": question, "save": save}, {"configurable": {"thread_id": thread}})


def numbered(passages):
    return "\n\n".join(f"[{n}] (from {p['source']})\n{p['text']}" for n, p in enumerate(passages, 1))
