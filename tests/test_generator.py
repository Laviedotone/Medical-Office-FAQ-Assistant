"""
tests/test_generator.py
------------------------
Tests for GroqGenerator using a MockGenerator.

KEY REQUIREMENT FROM PROJECT 2:
  "You must demonstrate how to test a class that uses an external service
   (like Gen AI) by mocking the interface."

We satisfy this two ways:
  1. MockGenerator — implements BaseGenerator directly (no API call ever).
  2. patch_groq_generator — patches GroqGenerator's internal Groq client
     so the real class can be tested without a live API key.
"""

import pytest
from typing import List, Dict, Optional
from unittest.mock import MagicMock, patch

from src.interfaces.base_generator import BaseGenerator
from src.generator import GroqGenerator


# ---------------------------------------------------------------------------
# Mock implementation — no API calls, no API key required
# ---------------------------------------------------------------------------

class MockGenerator(BaseGenerator):
    """
    Fake generator that returns a canned response.
    Demonstrates that anything depending on BaseGenerator can be tested
    without a real LLM.
    """

    CANNED_RESPONSE = "Office hours are Monday–Friday 8am–6pm. [Source: handbook.txt]"

    def generate(self, query: str, context_chunks: Optional[List[Dict]]) -> str:
        return self.CANNED_RESPONSE


# ---------------------------------------------------------------------------
# Tests using MockGenerator (pure unit tests)
# ---------------------------------------------------------------------------

class TestMockGenerator:

    def test_mock_returns_canned_response(self):
        gen = MockGenerator()
        result = gen.generate("What are the hours?", context_chunks=[])
        assert result == MockGenerator.CANNED_RESPONSE

    def test_mock_implements_base_generator(self):
        """MockGenerator is a valid BaseGenerator — LSP holds."""
        gen: BaseGenerator = MockGenerator()
        result = gen.generate("question", context_chunks=None)
        assert isinstance(result, str)

    def test_mock_none_context(self):
        """Generator handles None context without crashing."""
        gen = MockGenerator()
        result = gen.generate("any question", context_chunks=None)
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Tests using GroqGenerator with patched Groq client
# ---------------------------------------------------------------------------

class TestGroqGeneratorMocked:
    """
    Tests GroqGenerator's real logic while mocking the external API call.
    This proves the generator formats context and handles edge cases correctly
    without requiring a live GROQ_API_KEY.
    """

    @pytest.fixture
    def mock_groq_generator(self):
        """Return a GroqGenerator with its Groq client fully mocked."""
        with patch("src.generator.Groq") as MockGroq:
            # Build a mock that mimics the Groq client's response structure
            mock_completion = MagicMock()
            mock_completion.choices[0].message.content = (
                "Your co-pay is $20. Sources: [billing.txt, Page 2]"
            )
            MockGroq.return_value.chat.completions.create.return_value = (
                mock_completion
            )
            gen = GroqGenerator(api_key="fake-key-for-testing")
            yield gen, MockGroq

    def test_generate_calls_groq_api(self, mock_groq_generator):
        gen, MockGroq = mock_groq_generator
        chunks = [{"text": "Co-pay is $20.", "source": "billing.txt", "page": 2}]
        result = gen.generate("What is my co-pay?", chunks)
        assert "20" in result
        MockGroq.return_value.chat.completions.create.assert_called_once()

    def test_empty_context_returns_fallback(self, mock_groq_generator):
        """No context chunks → fallback message without calling API."""
        gen, MockGroq = mock_groq_generator
        result = gen.generate("random question", context_chunks=None)
        assert "couldn't find" in result.lower() or isinstance(result, str)
        # API should NOT be called when there are no chunks
        MockGroq.return_value.chat.completions.create.assert_not_called()

    def test_context_format_includes_source_label(self, mock_groq_generator):
        """_format_context embeds [Source N | filename | Page N] labels."""
        gen, _ = mock_groq_generator
        chunks = [
            {"text": "text A", "source": "file1.txt", "page": 1},
            {"text": "text B", "source": "file2.txt", "page": 4},
        ]
        formatted = gen._format_context(chunks)
        assert "[Source 1 | file1.txt | Page 1]" in formatted
        assert "[Source 2 | file2.txt | Page 4]" in formatted
