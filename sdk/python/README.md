# Ragrep Python client

Connect to a running Ragrep knowledge service with Python 3.11 or newer. Configure and synchronize at least one source before searching.

```python
from ragrep_client import KnowledgeClient

async def search(service_url: str, service_token: str) -> None:
    async with KnowledgeClient(service_url, service_token) as client:
        page = await client.search({"query": "handbook"})
```

The calling application supplies the service URL and bearer token. See the [SDK guide](https://github.com/fntune/ragrep/blob/main/sdk/README.md) for installation from source, streaming, and error handling.
