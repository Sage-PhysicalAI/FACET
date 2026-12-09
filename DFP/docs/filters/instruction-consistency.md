[English](instruction-consistency.md) | [简体中文](instruction-consistency.zh.md)

# Instruction consistency (InstructionConsistencyFilter)

`InstructionConsistencyFilter` is an episode-level filter: it uses a vision-language model (VLM) to check whether the initial scene in the first frame of an episode clearly contradicts the task instruction. It only looks at the first frame and does not judge actions, timing or completion; the instruction and any text that appears in the image are explicitly treated by the prompt as data to be evaluated, not as instructions to the model. The default is `report_only: true`: it only records the verdict and removes no data.

This filter decodes video and resizes images, so it depends on the optional extra: `pip install '.[diagnostics]'` (PyAV, Pillow). It also needs a working VLM service; see the next section.

## Credentials and service URL

The VLM credentials and the S3 credentials live in the same S3 credentials file: an INI file whose path is given by the environment variable `PETRELOSS_CONF` (`~/.petreloss.conf` by default). The VLM uses its `[vlm]` section:

```ini
[vlm]
deep_infer_api_key = <your-api-key>
deep_infer_host = https://your-vlm-endpoint.example.com
```

- Both `deep_infer_api_key` and `deep_infer_host` must be provided. The API key carries no `Bearer` prefix; the client adds it when sending. Environment variables with the same names are not read.
- `deep_infer_host` must be an HTTPS URL without credentials, query string or fragment; its path may be empty, `/v1` or `/v1/chat/completions`. The client always normalizes it to `<host>/v1/chat/completions`.
- The server must be compatible with multimodal OpenAI Chat Completions requests; see "Shared VLM client" for the request and response formats.

The key is not written to YAML or to result snapshots. The resolved service URL (`service_url`) and the prompt digest (`prompt_sha256`) are written to the resolved config (the final configuration after all configuration layers are merged), so they appear in `config.json` / `manifest.json` in the result directory and take part in the rerun consistency comparison: after the service URL changes, rerunning against the same `--output` / `--work` target is judged a configuration mismatch. At call time the client reads the credentials file again and verifies that the service URL is the same as when the configuration was resolved.

## Decision logic

1. **Get the instruction**: read `task_index` from the data row first and map it through `meta/tasks`; when the data row has no `task_index`, read the single text in the episode metadata (the `tasks` column of `meta/episodes`). The `instruction` setting can explicitly override this with a fixed text.
2. **Get the first frame**: for each view in `video_keys`, take only the first frame of the episode, resize it so that the longest side is at most `image_size` pixels and encode it as JPEG; one request contains all views. For shared MP4 files, the first frame is located by the video time offset of the episode; the video file is first downloaded to a size-limited local cache (`cache_dir`, `cache_max_bytes`) and then decoded by seeking to the PTS.
3. **Request the VLM**: call each model in `models` once, asking it to return only `{"verdict": "aligned|misaligned|uncertain", "reason": "..."}`. When the verdicts of all models agree, that verdict is used; otherwise the result is recorded as `uncertain`.
4. **Produce the result**: follow the table below.

| Case | `report_only: true` (default) | `report_only: false` |
| --- | --- | --- |
| All models `aligned` | `PASS` | `PASS`: only means that no clear conflict was found, not that the action has been completed |
| All models `misaligned` | `PASS`; the verdict is still recorded in metrics and events | `FILTER` |
| `uncertain`, or the models disagree | `PASS` | `NOT_APPLICABLE` (`na_reason=uncertain_or_disagreement`), handed to `not_applicable_policy` |
| Any model call fails | `FAILED` | `FAILED` |

Call failures include HTTP errors, network errors and timeouts, timeouts while waiting for a concurrency slot or the rate lock, and malformed responses. There is no automatic retry; a failure is reported as `failed` as is and is never disguised as a misalignment. When you rerun after fixing the problem, the results of models that already succeeded are read from the cache.

If the slice received does not start at the beginning of the episode (`frame_offset != 0`), the filter returns `NOT_APPLICABLE` (`na_reason=episode_first_frame_unavailable`) and never treats the first frame of the clip as the first frame of the episode. Therefore place it in the first group, where it evaluates the original episode in parallel with other filters. For a low-cost first pass, configure only one global view.

## Configuration parameters

Repository template: `configs/filters/instruction_consistency.yaml`. Example with placeholders:

```yaml
type: InstructionConsistencyFilter
not_applicable_policy: keep
video_keys: [observation.images.top]
models: [<model name served by the endpoint>]
image_size: 512
instruction: null
cache_dir: /path/to/cache/media
cache_max_bytes: 21474836480
verdict_cache_max_bytes: 67108864
request_timeout: 120.0
max_concurrent_requests: 2
min_request_interval: 1.0
queue_timeout: 300.0
report_only: true
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `video_keys` | list[str] | `[]` (validation requires a non-empty list) | Video views (LeRobot video feature names) to take the first frame from; must not repeat; one frame is taken per view |
| `models` | list[str] | no default, required | The model names the endpoint actually serves; non-empty, without repeats, no whitespace in a name; each model evaluates the same images and instruction once |
| `image_size` | int | `512` | Pixel limit for the longest side of the first frame, range 32–2048 |
| `instruction` | str / `null` | `null` | Explicit override with a fixed task text; when null, the instruction is read from the data |
| `cache_dir` | str | `/tmp/dfp-media-cache` | Root of the local cache (the video object cache, the VLM verdict cache and the rate locks all live under it); non-empty |
| `cache_max_bytes` | int | `21474836480` (20 GiB) | Capacity limit of the video object cache (bytes), `>= 1` |
| `verdict_cache_max_bytes` | int | `67108864` (64 MiB) | Capacity limit of the VLM verdict cache (bytes), `>= 1` |
| `request_timeout` | float | `120.0` | Timeout of a single VLM request (seconds); must be a finite positive number |
| `max_concurrent_requests` | int | `2` | Upper limit of concurrent requests on the same host, `>= 1` |
| `min_request_interval` | float | `1.0` | Minimum interval between two request starts on the same host (seconds); must be finite and `>= 0` |
| `queue_timeout` | float | `300.0` | Longest time to wait for a concurrency slot or the rate lock (seconds); must be a finite positive number; a timeout is treated as a call failure |
| `report_only` | bool | `true` | Report only: return `PASS` whatever the verdict |
| `not_applicable_policy` | `keep` / `filter` | `keep` | Whether to keep or filter on NA |

## Rate limiting and caching

`max_concurrent_requests` and `min_request_interval` limit the concurrency and the request rate on a single host through file locks in the shared cache directory (`<cache_dir>/vlm/limits`). Workers on the same host should use the same `cache_dir` and limits; across machines you need to allocate a budget per machine, as there is no distributed rate limiter.

The result cache key is a digest of `{model, endpoint, prompt, images}` (the prompt contains the instruction and the evidence information of each view), so an identical request is not sent twice. The cache does not depend on the API key; if different permissions or model deployments would change the response, isolate the cache directory. The VLM is an external service; the cache only guarantees that identical requests are not repeated, not numerical reproducibility across model deployment versions.

## Events and metrics

| `event_type` | Trigger condition | Coverage |
| --- | --- | --- |
| `instruction_scene_misaligned` | The final verdict is `misaligned` (whether or not `report_only` is set) | First frame (`length: 1`) |
| `instruction_scene_uncertain` | The final verdict is `uncertain` | First frame (`length: 1`) |

The `video_key` of the event is the first view in `video_keys`, and `error_reason` contains the instruction and the verdict and reason of each model. When NA is returned, the framework appends an `evaluation_unavailable` event (see [How filters combine](index.md)).

The metrics of each slice contain `judges` (indexed by model name, with `verdict`, `reason` and `cache_key`), `evidence` (the `video_key`, `frame` and `time` of each view), `report_only` and `verdict`; on NA there is also `na_reason`.

| `na_reason` | Trigger condition |
| --- | --- |
| `episode_first_frame_unavailable` | The slice has `frame_offset != 0` |
| `missing_or_multiple_instructions` | The instruction is missing or blank, or the episode contains several instructions |
| `insufficient_video_evidence` | No first frame can be obtained for a view (the metrics also contain `video_key`) |
| `uncertain_or_disagreement` | Only with `report_only: false`: the verdict is `uncertain` or the models disagree |

## Shared VLM client

`dfp.utils.vlm` provides a transport-only Chat Completions client without any semantic filtering:

```python
from pathlib import Path
from dfp.utils.vlm import VLMClient, VLMError, image_data_url

client = VLMClient(timeout=120)
frames = [image_data_url(Path("frame.jpg").read_bytes())]

for model in ["model-a", "model-b"]:  # the model names your endpoint serves
    try:
        result = client.chat(
            "Based on the images given in chronological order, judge whether the demonstration follows the instruction: pick up the cup.",
            model=model,
            image_urls=frames,
        )
        print(model, result.content)
    except VLMError as error:
        # A service failure must not be treated as a mismatch between the demonstration and the instruction.
        print(model, str(error))
```

Omit `image_urls` to send plain text. Images can be HTTPS URLs or JPEG/PNG data URLs; encode local images with `image_data_url` first. Multiple images are sent in the order the caller provides. The first-frame prompt and the verdict logic are implemented by InstructionConsistencyFilter: every model listed in `models` is called once; when the models disagree, the result is judged uncertain, and the episode is kept by default. The interface uses a single Bearer API key. `model` must be a non-empty name without whitespace.

The request body follows the OpenAI Chat Completions format: `{"model", "messages": [{"role": "user", "content": ...}], "stream": false}`, where `content` is a list when images are attached (`{"type": "text", "text": ...}` and `{"type": "image_url", "image_url": {"url": ...}}`) and is directly the prompt string when no images are attached. The response must contain `choices[0].message.content` (a non-empty string) and `choices[0].finish_reason` (which must be `stop`); the optional `id` must be a string.

Each `chat` call sends exactly one request and does not retry automatically; concurrency, rate limiting, caching and retry budgets are the caller's responsibility. HTTP errors, network errors, empty responses, malformed responses and responses that do not finish with `stop` raise `VLMError`. Error messages contain neither the service response body nor the key or the request content; the client refuses redirects so that authentication information is not forwarded.

For the complete run steps, see [End-to-end example](../tutorial.md).
