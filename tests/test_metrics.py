from edgefit.metrics import parse_timings


def test_parse_prompt_and_generation_timings():
    output = (
        "llama_print_timings: prompt eval time = 120.00 ms / 24 tokens "
        "( 200.00 tokens per second)\n"
        "llama_print_timings: eval time = 500.00 ms / 50 tokens "
        "( 100.00 tokens per second)"
    )
    assert parse_timings(output) == {
        "prompt_tokens_per_second": 200.0,
        "generation_tokens_per_second": 100.0,
        "time_to_first_token_ms": 120.0,
        "prompt_tokens": 24,
        "generation_tokens": 50,
    }


def test_missing_timings_are_null():
    assert parse_timings("no timing lines")["generation_tokens_per_second"] is None
