"""
generator.py
------------
The final stage of the RAG pipeline.

Takes the user's question and the retrieved context chunks and calls
Groq's API (llama-3.3-70b-versatile) to compose a grounded, cited answer.

Why Groq?
  - Free tier available at console.groq.com — no billing info required
  - Extremely fast responses (runs on custom LPU hardware)
  - Uses the exact same API format as OpenAI, so the code is nearly identical
  - llama-3.3-70b-versatile is a powerful open-source model with excellent
    instruction-following — great for strict RAG prompts

Key design choices that prevent hallucinations:
  1. Temperature = 0.1  (near-deterministic; minimal creative deviation)
  2. System prompt explicitly forbids going outside the provided context
  3. System prompt requires a "Sources:" section with document + page citations
  4. Chunks are labeled [Source 1], [Source 2], … in the prompt so the model
     can reference them naturally in prose
  5. If no context is provided (retriever returned None), we return a
     canned "not found" message without ever calling the LLM — this
     eliminates the risk of the model fabricating information when evidence
     is absent
"""

from typing import List, Dict, Optional
from groq import Groq


# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are MedBot, a knowledgeable and professional AI assistant for Greenfield Family Medical Clinic.

Your ONLY job is to answer patient and staff questions using the CONTEXT PASSAGES provided below.

STRICT RULES (follow every rule, no exceptions):
1. Base your answer EXCLUSIVELY on the provided context passages. Do NOT use any outside knowledge.
2. If the context does not contain the answer, respond EXACTLY with:
   "I'm sorry, I could not find information about that in our clinic's documentation. Please call our office at (618) 555-0192 for assistance."
3. NEVER fabricate, invent, or infer information not explicitly stated in the context.
4. NEVER speculate about medical diagnoses, treatments, or outcomes.
5. After your answer, you MUST include a "Sources:" section listing every context passage you drew from, using the format:
   Sources:
   - [Document Name], Page [X]
6. If multiple sources say different things about the same topic, acknowledge both.
7. Keep answers concise, clear, and professional — suitable for a patient reading in a waiting room.
8. Use plain language; avoid unexplained medical jargon.
9. For emergencies, always direct patients to call 911 or go to the nearest emergency room.
"""


class Generator:
    """
    Wraps the Groq Chat Completions API and formats the RAG prompt.
    The Groq SDK uses the exact same interface as the OpenAI SDK,
    so this is a near drop-in replacement.
    """

    MODEL = "llama-3.3-70b-versatile"  # Groq's most capable free model
    TEMPERATURE = 0.1                   # Very low to minimise hallucination
    MAX_TOKENS = 800                    # Enough for a thorough answer + citations

    def __init__(self, api_key: str):
        """
        Args:
            api_key: Groq API key from console.groq.com (free to create).
        """
        self.client = Groq(api_key=api_key)

    def generate(
        self,
        query: str,
        context_chunks: Optional[List[Dict]],
    ) -> str:
        """
        Compose a grounded answer using the query and retrieved chunks.

        Args:
            query:          The user's question exactly as typed.
            context_chunks: Retrieved chunk dicts from the Retriever, or None
                            if the retriever found no relevant content.

        Returns:
            A formatted string containing the answer followed by a Sources section.
        """
        # Guard: no relevant context found — return safe fallback, skip LLM call
        if not context_chunks:
            return (
                "I'm sorry, I could not find information about that in our clinic's "
                "documentation. Please call our office at (618) 555-0192 for assistance."
            )

        # Build a labeled context block so the model can reference each passage
        # by number in its response, and so we can generate the Sources section.
        context_block = self._format_context(context_chunks)

        # The user message contains both the context and the question.
        # Placing context BEFORE the question reduces the chance that the
        # model answers from memory.
        user_message = (
            f"CONTEXT PASSAGES:\n{context_block}\n\n"
            f"PATIENT QUESTION: {query}"
        )

        response = self.client.chat.completions.create(
            model=self.MODEL,
            temperature=self.TEMPERATURE,
            max_tokens=self.MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )

        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _format_context(self, chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into a numbered, labeled context block.

        Each passage is clearly delimited so the LLM knows exactly where
        one source ends and the next begins — reducing source confusion.

        Example output:
            [Source 1 | patient_handbook.txt | Page 3]
            Co-pays are due at the time of service...

            [Source 2 | insurance_billing_faq.txt | Page 1]
            We accept Blue Cross Blue Shield...
        """
        lines: List[str] = []
        for i, chunk in enumerate(chunks, start=1):
            header = f"[Source {i} | {chunk['source']} | Page {chunk['page']}]"
            lines.append(header)
            lines.append(chunk["text"])
            lines.append("")  # blank line between passages for readability

        return "\n".join(lines)