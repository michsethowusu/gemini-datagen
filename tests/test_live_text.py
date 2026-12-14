import asyncio
import json
from types import SimpleNamespace

from gemini_datagen.live_text import (LiveTextConfig, LiveTextRunner,
                                        article_recipe, parse_json_response,
                                        question_recipe, question_rows,
                                        search_query_recipe, search_query_rows,
                                        translation_recipe, twi_commentary_recipe)


class FakeSession:
    def __init__(self, text):
        self.text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def send_client_content(self, *args, **kwargs):
        return None

    async def receive(self):
        yield SimpleNamespace(server_content=SimpleNamespace(
            output_transcription=SimpleNamespace(text=self.text),
            turn_complete=True,
        ))


class FakeLiveClient:
    def __init__(self, text):
        self.text = text
        self.calls = []

    @property
    def aio(self):
        return self

    @property
    def live(self):
        return self

    def connect(self, model, config):
        self.calls.append((model, config))
        return FakeSession(self.text)


def test_parse_json_response_tolerates_fences_and_control_chars():
    raw = '```json\n{"entity":"Kumasi","note":"line\nbreak",}\n```'
    parsed = parse_json_response(raw)
    assert parsed["entity"] == "Kumasi"
    assert parsed["note"] == "line\nbreak"


def test_article_recipe_batches_across_keys_with_per_key_limiters():
    clients = {}
    payload = json.dumps({"articles": [{"title": "A", "article": "text"}]})

    def factory(key):
        clients[key] = FakeLiveClient(payload)
        return clients[key]

    config = LiveTextConfig(
        api_keys=["key-0", "key-1"],
        client_factory=factory,
        connect_config_factory=lambda: object(),
        workers_per_key=1,
    )
    items = [{"entity": f"Entity {i}", "description": "Ghana"} for i in range(4)]
    saved = []
    runner = LiveTextRunner(config)

    summary = asyncio.run(runner.run_batches(
        items,
        article_recipe(articles_per_entity=1, output_tokens=100),
        on_batch=lambda batch, rows, raw: saved.append(batch[0]["entity"]),
    ))

    assert summary.total == 4
    assert summary.done == 4
    assert summary.failed == 0
    assert len(saved) == 4
    assert len(clients["key-0"].calls) == 2
    assert len(clients["key-1"].calls) == 2


def test_twi_commentary_recipe_prompt_requests_asante_twi():
    prompt = twi_commentary_recipe().prompt_builder([
        {"entity": "Kumasi", "description": "A city in Ghana"}
    ])
    assert "Asante Twi" in prompt
    assert '"commentaries"' in prompt


def test_translation_recipe_prompt_includes_articles():
    prompt = translation_recipe().prompt_builder([{
        "entity": "Kumasi",
        "articles": [{"article_id": "7", "title": "History", "article": "Long body"}],
    }])
    assert "ARTICLE 7" in prompt
    assert '"translations"' in prompt
    assert "Asante Twi" in prompt


def test_search_query_recipe_maps_dynamic_json_keys():
    payload = json.dumps({"Accra": ["accra market", "accra traffic"]})
    config = LiveTextConfig(
        api_keys=["key-0"],
        client_factory=lambda key: FakeLiveClient(payload),
        connect_config_factory=lambda: object(),
    )
    summary = asyncio.run(LiveTextRunner(config).run_batches(
        [{"term": "Accra"}], search_query_recipe(batch_size=1)
    ))
    assert summary.done == 1
    assert [row["query"] for row in summary.results[0].rows] == [
        "accra market", "accra traffic"
    ]


def test_question_recipe_maps_dynamic_json_keys():
    rows = question_rows(
        {"accra traffic": ["Why is Accra traffic bad?", "When is rush hour in Accra?"]},
        [{"query": "Accra traffic", "entities": ["Accra"]}],
    )
    assert rows == [{
        "query": "Accra traffic",
        "entities": ["Accra"],
        "questions": ["Why is Accra traffic bad?", "When is rush hour in Accra?"],
    }]
