# 🤖 Customer Service Chatbot (Multi-Agent System)

This project is a **Multi-Agent Customer Service Chatbot** built using:

- 🧠 **Transformer models** for intent classification & sentiment analysis  
- 📚 **RAG (Retrieval Augmented Generation)** for FAQ answering instead of static JSON  
- 🔀 **LangGraph** for workflow orchestration between agents  
- 🖥️ **Streamlit** for an interactive UI with chat history & workflow visualization  

The chatbot mimics a real-world **customer support system** with multi-agent collaboration.

---

## ✨ Features
- Detects **customer intent** using Transformers  
- Performs **sentiment analysis** to detect frustration or escalation needs  
- Uses **RAG (Retrieval-Augmented Generation)** for dynamic FAQ answering  
- **Escalates to human agent** when confidence is low or sentiment is negative  
- Visualizes the **workflow graph diagram**  

---

## 🗂️ Project Structure
customer_service_chatbot/
│── app.py
│── graph.py
│── requirements.txt
│── README.md
│
├── agents/
│   ├── classifier_agent.py
│   ├── knowledge_agent.py   
│   ├── sentiment_agent.py
│   ├── escalation_agent.py
│
├── data/
│   └── faq.txt              # Raw FAQ pairs
│
└── vectorstore/
    └── faiss_index          # Stored embeddings



---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/passionate4phani/customer_support_multi-agent-system
   cd customer_support_multi-agent-system

2. **Create a virtual environment**
    ```bash
    conda create -n abc python=3.10 -y
    conda activate abc

3. **Install dependencies**
    ```bash
    pip install -r requirements.txt

    
4. **Start the Streamlit app**
    ```bash
    streamlit run app.py

