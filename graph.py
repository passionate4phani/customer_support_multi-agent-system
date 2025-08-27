from langgraph.graph import StateGraph, END
from typing import TypedDict, Dict, Any, List
from agents.classifier_agent import ClassifierAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.sentiment_agent import SentimentAgent
from agents.escalation_agent import EscalationAgent
from IPython.display import Image, display

# ------------------------
# Define App State
# ------------------------
class ChatState(TypedDict):
    query: str
    intent: str
    confidence: float
    sentiment: str
    answer: str
    escalated: bool

# ------------------------
# Initialize Agents
# ------------------------
classifier = ClassifierAgent()
knowledge = KnowledgeAgent()
sentiment = SentimentAgent()
escalation = EscalationAgent()

# ------------------------
# Node Functions
# ------------------------
def classify_node(state: ChatState) -> Dict[str, Any]:
    intent, confidence = classifier.classify(state["query"])
    return {"intent": intent, "confidence": confidence}

def knowledge_node(state: ChatState):
    answer = knowledge.search(state["query"])
    return {"answer": answer}

def sentiment_node(state: ChatState) -> Dict[str, Any]:
    sentiment_val = sentiment.analyze(state["query"])
    return {"sentiment": sentiment_val}

def escalation_node(state: ChatState) -> Dict[str, Any]:
    escalate = escalation.decide(state["confidence"], state["sentiment"], state["answer"])
    return {"escalated": escalate}

# ------------------------
# Build Graph
# ------------------------
workflow = StateGraph(ChatState)

workflow.add_node("classifier", classify_node)
workflow.add_node("knowledge", knowledge_node)
workflow.add_node("sentiment", sentiment_node)
workflow.add_node("escalation", escalation_node)

workflow.set_entry_point("classifier")
workflow.add_edge("classifier", "knowledge")
workflow.add_edge("knowledge", "sentiment")
workflow.add_edge("sentiment", "escalation")
workflow.add_edge("escalation", END)

graph = workflow.compile()

graph_png = graph.get_graph().draw_mermaid_png()
with open("workflow.png", "wb") as f:
    f.write(graph_png)