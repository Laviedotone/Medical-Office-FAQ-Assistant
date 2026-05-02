"""
src/generator.py
-----------------
Concrete LLM generator using the Groq API (llama3-70b-8192).

SOLID — Dependency Inversion Principle (DIP):
  Implements BaseGenerator. The QA loop depends on the abstraction,
  not on this class. Swap LLM providers by writing a new subclass.

SOLID — Single Responsibility Principle (SRP):
  This class has ONE job: given a query and context chunks, call
  the Groq API and return a formatted answer string.
"""

import os
from typing import List, Dict, Optional
from src.interfaces.base_generator import BaseGenerator

try:
    from groq import Groq
    _GROQ_AVAILABLE = True
except ImportError:
    _GROQ_AVAILABLE = False

SYSTEM_PROMPT = """You are MedBot, a helpful assistant for Greenfield Family Medical Clinic.
Your answers are grounded ONLY in the provided document excerpts.
If the answer is not in the excerpts, say: "I don't have that information in the clinic documents."
Always cite your sources at the end using the format: Sources: [filename, Page N]
Be concise, professional, and patient-friendly."""


class GroqGenerator(BaseGenerator):
    """Calls the Groq API to generate a grounded answer."""

    MODEL = "llama-3.3-70b-versatile"

    def __init__(self, api_key: Optional[str] = None):
        if not _GROQ_AVAILABLE:
            raise ImportError("groq package required. Run: pip install groq")
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")
        self._client = Groq(api_key=key)

    def generate(self, query: str, context_chunks: Optional[List[Dict]]) -> str:
        if not context_chunks:
            return ("I couldn't find relevant information in the clinic documents "
                    "to answer your question.")

        context_text = self._format_context(context_chunks)
        user_message = (
            f"Document excerpts:\n{context_text}\n\n"
            f"Patient question: {query}"
        )

        response = self._client.chat.completions.create(
            model=self.MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.1,
            max_tokens=600,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _format_context(self, chunks: List[Dict]) -> str:
        """Format retrieved chunks with labelled source anchors."""
        lines: List[str] = []
        for i, chunk in enumerate(chunks, start=1):
            lines.append(
                f"[Source {i} | {chunk['source']} | Page {chunk['page']}]"
            )
            lines.append(chunk["text"])
            lines.append("")
        return "\n".join(lines)
