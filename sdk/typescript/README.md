# Ragrep TypeScript client

Connect to a running Ragrep knowledge service from Node 18 or newer. Configure and synchronize at least one source before searching.

```ts
import { KnowledgeClient } from "@ragrep/client";

const client = new KnowledgeClient({ baseUrl: serviceUrl, token: serviceToken });
const page = await client.search({ query: "handbook" });
```

The calling application supplies the service URL and bearer token. See the [SDK guide](https://github.com/fntune/ragrep/blob/main/sdk/README.md) for installation from source, streaming, and error handling.
