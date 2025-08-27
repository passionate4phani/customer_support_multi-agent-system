class EscalationAgent:
    def decide(self, confidence: float, sentiment: str, answer: str) -> bool:
        if confidence < 0.5 or sentiment == "frustrated" or "not sure" in answer:
            return True
        return False
