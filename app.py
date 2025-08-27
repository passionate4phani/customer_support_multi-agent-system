import streamlit as st
from graph import graph

st.set_page_config(page_title="Customer Service Chatbot", layout="centered")
st.title("🤖 Customer Service Chatbot")

query = st.text_input("Ask me something:")
if query:
    result = graph.invoke({"query": query, "intent": "", "confidence": 0.0, "sentiment": "", "answer": "", "escalated": False})
    st.write(f"**Intent:** {result['intent']} (confidence: {result['confidence']:.2f})")
    st.write(f"**Sentiment:** {result['sentiment']}")
    st.write(f"**Answer:** {result['answer']}")
    if result["escalated"]:
        st.warning("⚠️ Escalated to human agent.")
    
    st.image("workflow.png", caption="Agent Workflow Graph")
