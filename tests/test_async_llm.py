import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.llm import Action, Llama, LLMError


@pytest.mark.parametrize("response_format", ["json_schema", "json_object"])
def test_api_provider_posts_openai_request_asynchronously(response_format):
    async def run():
        arrived, complete = asyncio.Event(), asyncio.Event()

        async def provider(request):
            assert str(request.url) == "https://provider.example/compat/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer test-key"
            body = json.loads(request.content)
            assert body["model"] == "api-model"
            assert body["response_format"]["type"] == response_format
            assert "chat_template_kwargs" not in body and "temperature" not in body
            assert body["max_completion_tokens"] == 512
            arrived.set()
            await complete.wait()
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "OUT_OF_SCOPE",
                                        "evidence": [],
                                        "field": None,
                                        "material_gap": False,
                                        "answer": [],
                                    }
                                )
                            },
                        }
                    ]
                },
            )

        settings = Settings(
            _env_file=None,
            llm_provider="api",
            llm_url="https://provider.example/compat/v1",
            llm_api_key="test-key",
            llm_model="api-model",
            llm_api_format=response_format,
            llm_api_token_field="max_completion_tokens",
            llm_api_send_temperature=False,
        )
        llama = Llama(settings, transport=httpx.MockTransport(provider))
        async with llama.client:
            decision = asyncio.create_task(llama.decide("A synthetic question", {}, [], 3))
            await asyncio.wait_for(arrived.wait(), 2)
            assert await llama.ready()
            assert not decision.done()
            complete.set()
            result, passages = await asyncio.wait_for(decision, 2)
            assert result.action == Action.OUT_OF_SCOPE and not passages

    asyncio.run(run())


def test_disabled_llm_has_no_network_requests_and_api_requires_explicit_config():
    with pytest.raises(ValueError):
        Settings(_env_file=None, llm_provider="local", llm_url="https://provider.example")
    with pytest.raises(ValueError):
        Settings(
            _env_file=None, llm_provider="api", llm_url="https://provider.example", llm_api_key=""
        )

    async def run():
        def unexpected(_request):
            raise AssertionError("Disabled inference must stay offline")

        settings = Settings(_env_file=None, llm_provider="disabled")
        llama = Llama(settings, transport=httpx.MockTransport(unexpected))
        async with llama.client:
            assert not await llama.ready()
            with pytest.raises(LLMError, match="LLM_DISABLED"):
                await llama.decide("test", {}, [], 3)

    asyncio.run(run())
