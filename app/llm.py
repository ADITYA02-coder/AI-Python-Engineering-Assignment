import requests

from app.config import OPENROUTER_API_KEY


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Use a free model available through OpenRouter.
MODEL_NAME = "openrouter/free"


def generate_answer(
    question: str,
    context: str,
) -> str:
    """
    Generate a grounded answer using OpenRouter.

    The model is explicitly instructed to answer
    only from the retrieved legal-document context.
    """

    system_prompt = """
You are a legal-document question answering assistant.

Your task is to answer questions ONLY from the supplied
retrieved legal-document context.

STRICT RULES:

1. Use ONLY the supplied context.
2. Do NOT use outside knowledge.
3. Do NOT invent facts, cases, judgments, dates,
   sections, constitutional provisions, or legal principles.
4. If the context does not contain enough information,
   respond exactly:

   "I'm sorry, but this information is not available
   in the supplied documents."

5. Give a clear and concise answer.
6. Preserve important legal terminology.
7. When the context contains relevant case names,
   mention them.
8. When page information is available in the context,
   identify the relevant document and page naturally.
9. Do not create fake citations.
10. Do not mention that you are an AI.
11. Do not answer questions unrelated to the supplied
    legal documents.

Answer structure when appropriate:

- Direct answer
- Important legal reasoning
- Relevant case/document references
"""
    user_prompt = f"""
Context from the supplied legal documents:

---------------- CONTEXT ----------------

{context}

-------------- END CONTEXT --------------

Question:

{question}

Answer the question using ONLY the context above.
"""

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0.1,
    }

    response = requests.post(
        OPENROUTER_URL,
        headers=headers,
        json=payload,
        timeout=60,
    )

    response.raise_for_status()

    data = response.json()

    return data["choices"][0]["message"]["content"]