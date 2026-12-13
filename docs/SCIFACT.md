# Hybrid search on the SciFact test set

On 14 December 2026, we tested the [v0.1.2 engine](https://github.com/fntune/ragrep/commit/18c87df47b7b0e3fc0bd961f1cfe577bde942092)
through the [signed Mac candidate](https://github.com/fntune/ragrep/commit/8eafb90) and
the Linux ARM64 release image. The Mac candidate has not completed Apple notarization.

We indexed all 5,183 public [SciFact documents](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)
in the BEIR collection. They produced 5,845 chunks. Each run sent all 300 test questions once
and repeated the same sequence five times. We ran five tests per product. All 18,000
requests completed without rejection, error, warning or fallback.

## Search measurements

Each cell shows the median across passes and the minimum and maximum in parentheses.
Five first passes and 25 repeat passes contributed to each product. Timings include a new
loopback HTTP connection, authentication, query embedding when needed, search, response
transfer and JSON parsing. A single Python client waited for each result. The Mac times
end at the app service response. They exclude screen drawing. Each test started with an
empty query cache and a loaded index. A first pass does not measure app startup or disk
cache eviction.

| Interface and pass | Median ms | p95 ms | p99 ms | Successful requests/s |
|---|---:|---:|---:|---:|
| Mac first | 7.26 (7.04–7.49) | 8.29 (8.18–8.98) | 9.57 (8.74–13.61) | 135 (132–138) |
| Mac repeat | 3.85 (3.30–5.13) | 4.71 (3.93–6.00) | 5.19 (4.21–8.00) | 255 (191–295) |
| Linux first | 4.33 (4.28–4.39) | 5.57 (5.38–5.64) | 6.71 (6.13–8.25) | 223 (220–227) |
| Linux repeat | 0.81 (0.77–0.88) | 1.08 (0.97–1.32) | 1.24 (1.14–1.60) | 1,180 (1,112–1,245) |

The 95th and 99th percentiles use the nearest rank. Each Linux test recorded 300
embedding cache misses and 1,500 hits. At two allocated virtual CPUs the single client
completed 112 first-pass and 590 repeat searches/s per allocated CPU. The model ran
outside that allocation. These are observed rates. Test concurrency and saturation on
your hardware before you size a production service.

## CPU and memory

| Process scope | First CPU ms/search | Repeat CPU ms/search | First memory MiB | Repeat memory MiB |
|---|---:|---:|---:|---:|
| Mac app, host, service and worker | 17.20 (16.96–17.93) | 3.65 (3.12–4.46) | 672 (568–685) | 676 (570–695) |
| Linux server | 1.10 (1.10–1.17) | 0.33 (0.30–0.37) | 75.47 (75.45–75.50) | 75.59 (75.48–75.78) |
| Separate MiniLM process on the Mac for Linux | 6.40 (6.34–6.45) | <0.001 | 119.34 (119.30–119.34) | 119.34 (119.30–119.34) |

CPU time includes work on all threads. We divided user and system CPU time by the
successful request count. We sampled the Mac process tree with the operating system's
process resource counters. Memory for the app is the sum of physical footprints.
The Linux process and its separate model use resident set size (RSS). These measures
differ. Do not compare the memory columns as a platform ratio. The client and Docker
virtual machine are outside the process totals.

- On the Mac, the idle app used 277 MiB (277–278) before indexing. A five-second
  observation used 0.81% of one core (0.65–1.59%). The app indexed 83.7 documents/s
  (78.8–85.6) including writes and waiting for publication. The sampled indexing peak
  was 550 MiB (541–585). The largest search sample was 695 MiB. We sampled at batch
  boundaries and about every 0.5 s during publication, and after each search pass.
  Shorter peaks can be missed. The signed app occupied 178 MiB on disk. Model files
  added 22.6 MiB. One Mac index generation used 25.5 MiB.
- On Linux the first loaded server used 68.25 MiB before search. The maximum reported
  RSS was 75.78 MiB. One generation used 26,279,633 bytes. That is 429 MiB per 100,000
  chunks by direct division. The test used 5,845 chunks. The normalized value does
  not predict the size of a different corpus. The one clean Linux build took 113.1 s.
  Four more server runs restored the same index without the query cache.

## Relevance and limits

| Interface | Normalized discounted cumulative gain at 10 | Recall at 10 |
|---|---:|---:|
| Mac app service | 0.6336 | 0.7498 |
| Linux server | 0.6556 | 0.8051 |

We used 339 positive judgments. We counted each document once within the first page
of ten results. We did not refill the page after removing duplicate passages. We
averaged the fraction of relevant documents found per question (recall). We also
gave earlier relevant documents more weight and divided by the best possible score
(nDCG). Both values were stable across all passes. These are scores against human
labels. Both interfaces used exact flat vector search. We did not test approximate
index recall here.

The Mac service combines up to 200 results and returns ten records. The server
received a request for ten passages. These paths can return different rankings.
Both used 384-dimensional quantized MiniLM, 512-token chunks, 64 tokens of overlap
and no external reranker. The app used its bundled FastEmbed runtime. The Docker
image called an OpenAI-compatible endpoint on the same Mac. Both used the same
model weights. ONNX Runtime versions and vectors can differ. Other local work ran
during some passes. This is a development machine test.

We discarded an initial Linux run because a test adapter averaged padding tokens
into the embeddings. The adapter now encodes one unpadded input at a time. We
rebuilt the index and started new query caches. A preliminary Mac sampler also
stopped when a short-lived worker exited. We repeated publication in a fresh profile.

See the [pass measurements](assets/scifact-v0.1.2.json) and the separate
[synthetic scale test](BENCHMARKS.md#1-offline-latency).

## Reproduce the test

Use an Apple Silicon Mac. We used a 14-core M4 Max with 36 GiB, macOS 27.2.1,
Python 3.12.12, OrbStack, Docker 29.8.2 and Compose 2.32.4. Run from the checkout root.
Use a fresh shell, a short temporary data path and a separate Compose project.
Keep the app test profile empty. Only use the public dataset.

```sh
base="$PWD/bench-out/scifact"
mkdir -p "$base"
uv venv --python 3.12 "$base/venv"
py="$base/venv/bin/python"
uv pip install --python "$py" onnxruntime==1.23.2 tokenizers==0.22.1 numpy==2.3.4
"$py" rust/tests/perf/bench/beir/prepare.py --dataset scifact --dense-kind flat \
  --doc-limit 0 --query-limit 0 --data-dir "$base/datasets" \
  --work-dir "$base/input" --meta "$base/meta.json"
shasum -a 256 "$base/datasets/scifact.zip"
```

The dataset SHA-256 was `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
The preparation script also writes a sample configuration. Each product uses the
settings below instead.

### Mac

[Build the app](../macos/README.md#developer-id-distribution) and set `APP` to the
absolute path of the signed bundle. The first run can download the model. To match
the indexing timings, copy a populated MiniLM cache into the new profile's
`models` directory before startup. Omit the copy for a first download.

```sh
export APP
export RAGREP_DATA_DIR="$(mktemp -d /tmp/ragrep-scifact.XXXXXXXX)"
"$APP/Contents/MacOS/Ragrep" &
export APP_PID=$!
```

Wait for the app to start. Use the same terminal.

```sh
"$py" scripts/bench/scifact.py publish "$base/input" "$base/mac-publish.json"
"$py" scripts/bench/scifact.py mac "$base/input" "$base/mac.json"
```

Quit the test app and its menu bar service. Keep the model snapshot for the next step.
Use a new temporary profile and a new output filename for each repeat.

### Linux server

Use a Docker runtime that routes `host.docker.internal` to the Mac loopback
interface. The model helper accepts requests only on loopback. It uses the
[MiniLM snapshot](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9)
from the Mac model cache. It checks the model digest before loading.
The following example uses the public source build. For the measured release image,
use only `compose.yaml` with registry access.

```sh
snapshot="$RAGREP_DATA_DIR/models/models--Xenova--all-MiniLM-L6-v2/snapshots/751bff37182d3f1213fa05d7196b954e230abad9"
export COMPOSE_PROJECT_NAME="ragrep-scifact-$(openssl rand -hex 5)"
export COMPOSE_FILE=compose.yaml:compose.build.yaml
export RAGREP_AUTH_TOKEN="$(openssl rand -hex 32)"
export RAGREP_OPENAI_API_KEY=""
export RAGREP_PORT=18986
export RAGREP_CONFIG_FILE="$PWD/scripts/bench/scifact.toml"
export RAGREP_RECORDS_FILE="$base/input/raw/bench-scifact/records.jsonl"
docker compose build server
"$py" scripts/bench/minilm.py "$snapshot" passage &
passage_pid=$!
```

Wait for the model process to report that it is ready. Build the document vectors
before switching the model to the query prefix.

```sh
docker compose run --rm publisher
kill "$passage_pid"
wait "$passage_pid" || true
"$py" scripts/bench/minilm.py "$snapshot" query &
export EMBED_PID=$!
docker compose up -d --wait server
"$py" scripts/bench/scifact.py server "$base/input" "$base/server.json"
curl -fsS "http://127.0.0.1:$RAGREP_PORT/metrics" | grep ragrep_embed_query_total
docker compose down
kill "$EMBED_PID"
```

Use a new Compose project each time. Rebuild or restore only the `g` directory
and `CURRENT` file of the measured index. Never reuse the query cache.
