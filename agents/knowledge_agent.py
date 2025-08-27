import faiss
import os
from sentence_transformers import SentenceTransformer
import numpy as np

class KnowledgeAgent:
    def __init__(self, faq_path="data/faq.txt", index_path="vectorstore/faiss_index"):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index_path = index_path
        self.questions, self.answers = [], []
        
        if not os.path.exists(index_path):
            os.makedirs("vectorstore", exist_ok=True)
            self._build_index(faq_path)
        else:
            self.index = faiss.read_index(index_path)
            with open("vectorstore/questions.txt") as fq, open("vectorstore/answers.txt") as fa:
                self.questions = fq.read().splitlines()
                self.answers = fa.read().splitlines()

    def _build_index(self, faq_path):
        with open(faq_path, "r") as f:
            lines = f.read().strip().split("\n\n")
        for block in lines:
            q = block.split("\n")[0].replace("Q: ", "").strip()
            a = block.split("\n")[1].replace("A: ", "").strip()
            self.questions.append(q)
            self.answers.append(a)

        embeddings = self.model.encode(self.questions, convert_to_numpy=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        faiss.write_index(self.index, self.index_path)
        with open("vectorstore/questions.txt", "w") as fq:
            fq.write("\n".join(self.questions))
        with open("vectorstore/answers.txt", "w") as fa:
            fa.write("\n".join(self.answers))

    def search(self, query: str, top_k=1) -> str:
        query_emb = self.model.encode([query], convert_to_numpy=True)
        D, I = self.index.search(query_emb, top_k)
        if len(I[0]) > 0:
            return self.answers[I[0][0]]
        return "I'm not sure, let me escalate this to a human agent."
