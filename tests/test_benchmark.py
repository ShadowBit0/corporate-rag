import json

import httpx
import pytest

from scripts.benchmark import completion, latency


@pytest.mark.parametrize(
    ("cached_tokens", "generated_tokens", "expected_error"),
    [(0, 2, None), (1, 2, "prompt cache"), (0, 1, "token counts")],
)
def test_completion_measures_a_full_uncached_stream(
    cached_tokens, generated_tokens, expected_error
):
    def server(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/completion"
        assert payload["prompt"] == [5, 6, 7]
        assert payload["n_predict"] == 2
        assert payload["stream"] and payload["ignore_eos"]
        assert not payload["cache_prompt"]
        events = [
            {"stop": False, "tokens": [9]},
            {
                "stop": True,
                "timings": {
                    "prompt_n": 3,
                    "predicted_n": generated_tokens,
                    "cache_n": cached_tokens,
                    "prompt_per_second": 250,
                    "predicted_per_second": 27,
                    "draft_n": 2,
                    "draft_n_accepted": 1,
                },
            },
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, text=stream + "data: [DONE]\n\n")

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(server)) as client:
        if expected_error:
            with pytest.raises(RuntimeError, match=expected_error):
                completion(client, [5, 6, 7], 2)
            return
        result = completion(client, [5, 6, 7], 2)
        assert result["prefill_tok_s"] == 250
        assert result["decode_tok_s"] == 27
        assert result["drafted_tokens"] == 2 and result["accepted_tokens"] == 1
        assert 0 <= result["ttft_ms"] <= result["completion_ms"]


def test_latency_uses_median_and_nearest_rank_p95():
    assert latency([42, 1, 5, 2, 3]) == {"p50": 3, "p95": 42}
