from functools import lru_cache
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


load_dotenv()


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration is missing or invalid."""


def _parse_non_negative_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < 0:
        raise ConfigurationError(f"{name} must be non-negative, got {value}.")
    return value


def _parse_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}.") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be positive, got {value}.")
    return value


MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_REVISIONS = _parse_non_negative_int("MAX_REVISIONS", 2)
REQUEST_TIMEOUT = _parse_positive_float("GROQ_TIMEOUT", 30.0)


@lru_cache(maxsize=1)
def get_model() -> ChatGroq:
    """Lazily create the ChatGroq client so importing the module does not require an API key."""
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ConfigurationError(
            "GROQ_API_KEY is not configured. Set a valid key in your environment or .env file."
        )
    return ChatGroq(
        model=MODEL,
        temperature=0,
        api_key=api_key,
        timeout=REQUEST_TIMEOUT,
        max_retries=2,
    )


def get_reviewer_model():
    """Return the structured-output reviewer model."""
    return get_model().with_structured_output(Review)


class Review(BaseModel):
    decision: Literal["PASS", "REVISE"] = Field(
        description="PASS only if the answer satisfies every review rule; otherwise REVISE."
    )
    feedback: str = Field(
        description="Short, specific feedback. Empty string when decision is PASS."
    )


class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    decision: str
    revision_count: int



def writer(state: State):
    """Agent 1: create the first answer."""
    # Writer generates an initial beginner-friendly explanation.
    response = get_model().invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are a beginner-friendly teacher. Explain the topic in 120-160 words. "
                    "Use simple language, one everyday analogy, and one tiny example."
                ),
            },
            {"role": "user", "content": f"Explain: {state['topic']}"},
        ]
    )
    return {
        "draft": response.content,
        "feedback": "",
        "decision": "",
        "revision_count": 0,
    }



# Verifier in the loop
def reviewer(state: State):
    """Agent 2: evaluate the current answer."""
    # Reviewer checks the draft against beginner-friendly rules.
    review = get_reviewer_model().invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are a strict reviewer. Check the answer using ONLY these rules:\n"
                    "1. It is easy for a beginner.\n"
                    "2. It contains an everyday analogy.\n"
                    "3. It contains a tiny concrete example.\n"
                    "4. It stays focused on the requested topic.\n"
                    "If any rule fails, choose REVISE and give one or two precise improvements."
                ),
            },
            {
                "role": "user",
                "content": f"Topic: {state['topic']}\n\nAnswer:\n{state['draft']}",
            },
        ]
    )
    return {"decision": review.decision, "feedback": review.feedback}




def reviser(state: State):
    """Agent 3: improve the answer using reviewer feedback."""
    # Reviser applies reviewer feedback to improve the draft.
    response = get_model().invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are a reviser. Improve the answer using the reviewer feedback. "
                    "Keep it beginner-friendly and concise. Return only the improved answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Topic: {state['topic']}\n\n"
                    f"Current answer:\n{state['draft']}\n\n"
                    f"Reviewer feedback:\n{state['feedback']}"
                ),
            },
        ]
    )
    return {
        "draft": response.content,
        "revision_count": state["revision_count"] + 1,
    }



def route_after_review(state: State):
    """The loop controller."""
    # Decide whether to revise again or end the loop.
    if state["decision"] == "PASS":
        return "done"
    if state["revision_count"] >= MAX_REVISIONS:
        return "done"
    return "revise"


def build_graph():
    """Build and compile the multi-agent feedback loop graph."""
    builder = StateGraph(State)
    builder.add_node("writer", writer)
    builder.add_node("reviewer", reviewer)
    builder.add_node("reviser", reviser)

    builder.add_edge(START, "writer")
    builder.add_edge("writer", "reviewer")
    builder.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"revise": "reviser", "done": END},
    )
    builder.add_edge("reviser", "reviewer")

    return builder.compile()


@lru_cache(maxsize=1)
def get_graph():
    """Return the compiled workflow graph."""
    return build_graph()


def run_workflow(topic: str):
    """Run the graph and return data that both the CLI and FastAPI UI can use."""
    # Compile the initial state for the workflow execution.
    initial_state: State = {
        "topic": topic,
        "draft": "",
        "feedback": "",
        "decision": "",
        "revision_count": 0,
    }

    final_state = initial_state.copy()
    events = []

    for update in get_graph().stream(initial_state, stream_mode="updates"):
        for node_name, values in update.items():
            final_state.update(values)
            events.append(
                {
                    "agent": node_name,
                    "draft": values.get("draft", ""),
                    "decision": values.get("decision", ""),
                    "feedback": values.get("feedback", ""),
                    "revision_count": final_state["revision_count"],
                }
            )

    return {
        "topic": topic,
        "events": events,
        "final_answer": final_state["draft"],
        "final_decision": final_state["decision"],
        "revision_count": final_state["revision_count"],
        "provider": "Groq",
        "model": MODEL,
    }





def run_demo(topic: str):
    """Small CLI version, useful if you want to demo without the browser."""
    result = run_workflow(topic)

    print("\n=== SELF-CORRECTING MULTI-AGENT DEMO ===")
    print(f"Provider: {result['provider']}")
    print(f"Model: {result['model']}")
    print(f"Topic: {topic}\n")

    for event in result["events"]:
        print(f"\n--- {event['agent'].upper()} ---")
        if event["agent"] in {"writer", "reviser"}:
            print(event["draft"])
        elif event["agent"] == "reviewer":
            print("Decision:", event["decision"])
            print("Feedback:", event["feedback"] or "No changes needed")

    print("\n=== FINAL ANSWER ===")
    print(result["final_answer"])
    print(f"\nFinal decision: {result['final_decision']}")
    print(f"Revisions used: {result['revision_count']}")


if __name__ == "__main__":
    topic = input("Enter a topic (example: What is an AI agent?): ").strip()
    if not topic:
        topic = "What is an AI agent?"
    run_demo(topic)
