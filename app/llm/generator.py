from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "stripe-rag"

class LLMGenerator:
    def __init__(self):
        self.llm = init_chat_model("groq:llama-3.1-8b-instant")

    def generate(self, query, context_docs):
        context = "\n\n".join([doc["text"] for doc in context_docs])

        prompt = f"""
You are a Stripe documentation assistant.

Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""

        response = self.llm.invoke(prompt)

        return response.content