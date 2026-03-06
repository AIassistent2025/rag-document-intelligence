import os
from typing import Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma

SYSTEM_PROMPT = """You are a precise document analyst. Your task is to answer the user's question \
based ONLY on the context extracted from the uploaded documents.

Rules:
- If the answer is not found in the context, respond with:
  "I couldn't find this information in the uploaded documents."
- Never fabricate facts or use external knowledge.
- Be concise and cite the source page when relevant.

Context:
{context}
"""


class RAGChain:
    """
    Retrieval-Augmented Generation chain.
    Retrieves the top-k relevant chunks from ChromaDB,
    builds a context string, and generates an answer with source citations.
    """

    def __init__(self, vectorstore: Chroma, model: str = "gpt-4o-mini", k: int = 5):
        self.retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
        self.llm   = ChatOpenAI(model=model, temperature=0)
        self.chain = (
            ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", "{question}")
            ])
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str) -> Dict:
        """
        Run a RAG query.
        Returns:
            {
                "answer":  str,
                "sources": [{"source": str, "page": int}, ...]
            }
        """
        docs = self.retriever.invoke(question)

        context = "\n\n".join([
            f"[Page {d.metadata.get('page', 0) + 1}]: {d.page_content}"
            for d in docs
        ])

        answer = self.chain.invoke({"context": context, "question": question})

        # Deduplicate sources
        sources: List[Dict] = []
        seen = set()
        for d in docs:
            page   = d.metadata.get("page", 0) + 1
            source = os.path.basename(d.metadata.get("source", "unknown"))
            key    = (source, page)
            if key not in seen:
                sources.append({"source": source, "page": page})
                seen.add(key)

        return {"answer": answer, "sources": sources}
