"""Modal deployment for the gemini-datagen text API.

One container serves every request so the Live session pool (one pooled
websocket per `WORKERS_PER_KEY` slot per key) is shared — that pool IS the
capacity, so splitting it across containers would not add throughput.

    # one-time: put the keys in a Modal secret
    modal secret create gemini-datagen \
        GEMINI_KEYS=<key1>,<key2>,... \
        SERVICE_API_KEYS=<token-for-your-users>

    # deploy
    modal deploy modal_app.py

    # try it
    curl https://<workspace>--gemini-datagen-api-api.modal.run/v1/capacity
"""

from pathlib import Path

import modal

SRC = Path(__file__).resolve().parent / "src"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.110",
        "uvicorn>=0.29",
        "google-genai>=2.0",
        "pyarrow>=12",
    )
    .add_local_dir(SRC, "/root/src")
    .env({"PYTHONPATH": "/root/src"})
)

app = modal.App("gemini-datagen-api")


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("gemini-datagen")],
    timeout=3600,
    scaledown_window=300,
    max_containers=1,  # the session pool is the capacity; keep it in one place
)
@modal.concurrent(max_inputs=128)
class Api:
    @modal.enter()
    def build(self):
        from gemini_datagen.server import create_app

        self.fastapi = create_app()

    @modal.asgi_app()
    def api(self):
        return self.fastapi
