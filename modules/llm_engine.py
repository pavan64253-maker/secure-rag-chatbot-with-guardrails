import os
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from prompts.system_prompt import SYSTEM_PROMPT


def generate_answer(question, context):
    model_name = os.getenv("LLM_MODEL", "llama3.2")
    llm = ChatOllama(
        model=model_name,
        temperature=0,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"""
Document Context:
{context}

User Question:
{question}

Answer using only the document context.
"""
        ),
    ]

    response = llm.invoke(messages)
    return response.content
