from transformers import pipeline

class ClassifierAgent:
    def __init__(self):
        # Zero-shot classification (no fine-tuning needed)
        self.classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        self.labels = ["billing", "tech support", "general"]

    def classify(self, query: str) -> str:
        result = self.classifier(query, self.labels)
        return result["labels"][0], result["scores"][0]  
