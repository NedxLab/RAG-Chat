from app.ai.llm_client import LLMClient


class SummarizingLLM(LLMClient):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def _completion(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.2) -> str | None:
        self.prompts.append(prompt)
        return (
            "Start with brows because they frame the face.\n\n"
            "Check out the full video here: https://example.com/wrong\n\n"
            "Want the everyday version?"
        )


def test_format_answer_response_places_single_link_before_final_follow_up() -> None:
    raw = (
        "Start with brows because they frame the face. (Referring to video 2)\n\n"
        "Check out the full video here: https://example.com/old\n\n"
        "Do you want the everyday version?"
    )

    cleaned = LLMClient._sanitize_response(raw)
    formatted = LLMClient._format_answer_response(cleaned, "https://example.com/reel")

    assert "(Referring to video 2)" not in formatted
    assert formatted.count("https://example.com/reel") == 1
    assert "https://example.com/old" not in formatted
    assert formatted.splitlines()[-1] == "Do you want the everyday version?"


def test_ensure_answer_length_summarizes_with_query_and_full_text() -> None:
    llm = SummarizingLLM()
    long_text = (
        ("This is a relevant but overly long answer about brows and beginner makeup. " * 30)
        + "\n\nCheck out the full video here: https://example.com/reel\n\n"
        + "Want the everyday version?"
    )
    query = "Which beginner makeup step should I start with? brows"

    formatted = llm._ensure_answer_length(long_text, query, "https://example.com/reel")

    assert len(formatted) <= 1000
    assert formatted.count("https://example.com/reel") == 1
    assert "https://example.com/wrong" not in formatted
    assert formatted.splitlines()[-1] == "Want the everyday version?"
    assert query in llm.prompts[0]
    assert long_text in llm.prompts[0]
