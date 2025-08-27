from textblob import TextBlob

class SentimentAgent:
    def analyze(self, query: str) -> str:
        polarity = TextBlob(query).sentiment.polarity
        if polarity < -0.3:
            return "frustrated"
        elif polarity > 0.3:
            return "happy"
        else:
            return "neutral"
