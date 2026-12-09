[English](instruction-consistency.md) | [简体中文](instruction-consistency.zh.md)

# 指令一致性（InstructionConsistencyFilter）

`InstructionConsistencyFilter` 是 episode 级 Filter：用视觉语言模型（VLM）检查 episode 首帧的初始场景是否与任务指令明显矛盾。它只看首帧，不判断动作、时序或完成情况；指令和图像中出现的文字被提示词明确视为待评估的数据，而不是给模型的指令。默认 `report_only: true`：只记录结论，不删除任何数据。

本 Filter 需要解码视频并缩放图片，依赖可选 extra：`pip install '.[diagnostics]'`（PyAV、Pillow）。它还需要一个可用的 VLM 服务，见下一节。

## 凭据与服务地址

VLM 凭据与 S3 凭据写在同一个 S3 凭据文件里：一个 INI 格式文件，路径由环境变量 `PETRELOSS_CONF` 指定，默认 `~/.petreloss.conf`。VLM 使用其中的 `[vlm]` 节：

```ini
[vlm]
deep_infer_api_key = <your-api-key>
deep_infer_host = https://your-vlm-endpoint.example.com
```

- `deep_infer_api_key` 与 `deep_infer_host` 都必须提供。API key 不带 `Bearer` 前缀，客户端发送时自动加上；同名的环境变量不会被读取。
- `deep_infer_host` 必须是不含凭据、查询串和 fragment 的 HTTPS 地址，路径可为空、`/v1` 或 `/v1/chat/completions`；客户端一律把它规范化为 `<host>/v1/chat/completions`。
- 服务端需要兼容 OpenAI Chat Completions 的多模态请求，请求与响应格式见“共享 VLM 客户端”。

密钥不写入 YAML 或结果快照。解析后的服务地址（`service_url`）与提示词摘要（`prompt_sha256`）写入 resolved config（合并全部配置层后的最终配置），因此出现在结果目录的 `config.json` / `manifest.json` 中，并参与重跑一致性比对：更换服务地址后，对同一个 `--output` / `--work` 目标重跑会被判为配置不一致。调用时客户端会重新读取凭据文件，并校验服务地址与配置解析时一致。

## 判断逻辑

1. **取指令**：优先读取数据行的 `task_index` 并映射 `meta/tasks`；数据行没有 `task_index` 时，读取 episode 元数据（`meta/episodes` 的 `tasks` 列）里单个文本。`instruction` 配置可以显式覆盖为一个固定文本。
2. **取首帧**：每个 `video_keys` 视角只取 episode 首帧，缩放到最长边不超过 `image_size` 像素并编码为 JPEG，同一次请求包含全部视角。共享 MP4 根据 episode 的视频时间偏移定位首帧；视频文件先下载到有容量限制的本地缓存（`cache_dir`、`cache_max_bytes`），再按 PTS seek 解码。
3. **请求 VLM**：对 `models` 中的每个模型各调用一次，要求只返回 `{"verdict": "aligned|misaligned|uncertain", "reason": "..."}`。各模型结论一致时取该结论，否则记为 `uncertain`。
4. **给出结果**：按下表。

| 情况 | `report_only: true`（默认） | `report_only: false` |
| --- | --- | --- |
| 所有模型 `aligned` | `PASS` | `PASS`：只表示未发现明显冲突，不表示动作已经完成 |
| 所有模型 `misaligned` | `PASS`，结论照常记入 metrics 与事件 | `FILTER` |
| `uncertain`，或模型之间有分歧 | `PASS` | `NOT_APPLICABLE`（`na_reason=uncertain_or_disagreement`），交给 `not_applicable_policy` |
| 任一模型调用失败 | `FAILED` | `FAILED` |

调用失败包括 HTTP 错误、网络异常与超时、等待并发名额或速率锁超时、响应格式错误。没有自动重试，失败会原样报告为 `failed`，绝不伪装成不一致；修复后重新运行时，已经成功的模型结果会从缓存读取。

若收到的 slice 起点不是 episode 开头（`frame_offset != 0`），返回 `NOT_APPLICABLE`（`na_reason=episode_first_frame_unavailable`），不会把片段首帧当作 episode 首帧。因此应把它放在第一个 group，与其他 Filter 并行评估原始 episode。低成本初筛建议只配置一个全局视角。

## 配置参数

仓库模板：`configs/filters/instruction_consistency.yaml`。带占位符的示例：

```yaml
type: InstructionConsistencyFilter
not_applicable_policy: keep
video_keys: [observation.images.top]
models: [<端点提供的模型名>]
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

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `video_keys` | list[str] | `[]`（校验要求非空） | 取首帧的视频视角（LeRobot video feature 名），不得重复；每个视角各取一帧 |
| `models` | list[str] | 无默认值，必填 | 端点实际提供的模型名，非空且不得重复，名称不含空白字符；每个模型各评估一次相同图片和指令 |
| `image_size` | int | `512` | 首帧最长边的像素上限，范围 32–2048 |
| `instruction` | str / `null` | `null` | 显式覆盖为一个固定任务文本；null 时从数据读取指令 |
| `cache_dir` | str | `/tmp/dfp-media-cache` | 本地缓存根目录（视频对象、VLM 结论缓存与限流锁都在其下）；非空 |
| `cache_max_bytes` | int | `21474836480`（20 GiB） | 视频对象缓存容量上限（字节），`>= 1` |
| `verdict_cache_max_bytes` | int | `67108864`（64 MiB） | VLM 结论缓存容量上限（字节），`>= 1` |
| `request_timeout` | float | `120.0` | 单次 VLM 请求的超时（秒），必须为有限正数 |
| `max_concurrent_requests` | int | `2` | 同一台主机上的并发请求上限，`>= 1` |
| `min_request_interval` | float | `1.0` | 同一台主机上两次请求发起之间的最小间隔（秒），必须有限且 `>= 0` |
| `queue_timeout` | float | `300.0` | 等待并发名额或速率锁的最长时间（秒），必须为有限正数；超时按调用失败处理 |
| `report_only` | bool | `true` | 只报告：无论结论如何都返回 `PASS` |
| `not_applicable_policy` | `keep` / `filter` | `keep` | NA 时保留还是过滤 |

## 限流与缓存

`max_concurrent_requests` 和 `min_request_interval` 通过共享缓存目录（`<cache_dir>/vlm/limits`）内的文件锁限制单台主机上的并发与发起速率。同机 worker 应使用相同的 `cache_dir` 和限制；跨机器需要按机器分配预算，没有分布式限流器。

结果缓存键是 `{model, endpoint, prompt, images}` 的摘要（prompt 中含指令与各视角的证据信息），相同请求不重复调用。缓存不依赖 API 密钥；不同权限或模型部署若会改变响应，应隔离缓存目录。VLM 是外部服务，缓存只保证相同请求不重复调用，不保证跨模型部署版本的数值可复现性。

## 事件与指标

| `event_type` | 触发条件 | 覆盖范围 |
| --- | --- | --- |
| `instruction_scene_misaligned` | 最终结论为 `misaligned`（无论是否 `report_only`） | 首帧（`length: 1`） |
| `instruction_scene_uncertain` | 最终结论为 `uncertain` | 首帧（`length: 1`） |

事件的 `video_key` 为 `video_keys` 中的第一个视角，`error_reason` 含指令、各模型的结论与理由。返回 NA 时由框架追加 `evaluation_unavailable` 事件（见[组合规则](index.zh.md)）。

每个 slice 的 metrics 包含 `judges`（按模型名索引，含 `verdict`、`reason`、`cache_key`）、`evidence`（每个视角的 `video_key`、`frame`、`time`）、`report_only` 和 `verdict`；NA 时另有 `na_reason`。

| `na_reason` | 触发条件 |
| --- | --- |
| `episode_first_frame_unavailable` | slice 的 `frame_offset != 0` |
| `missing_or_multiple_instructions` | 指令缺失、空白，或 episode 含多个指令 |
| `insufficient_video_evidence` | 某个视角取不到首帧（metrics 另含 `video_key`） |
| `uncertain_or_disagreement` | 仅 `report_only: false`：结论为 `uncertain` 或模型间有分歧 |

## 共享 VLM 客户端

`dfp.utils.vlm` 提供一个只负责传输的 Chat Completions 客户端，不含任何语义过滤：

```python
from pathlib import Path
from dfp.utils.vlm import VLMClient, VLMError, image_data_url

client = VLMClient(timeout=120)
frames = [image_data_url(Path("frame.jpg").read_bytes())]

for model in ["model-a", "model-b"]:  # 端点实际提供的模型名
    try:
        result = client.chat(
            "根据按时间顺序给出的图片，判断演示是否符合指令：拿起杯子。",
            model=model,
            image_urls=frames,
        )
        print(model, result.content)
    except VLMError as error:
        # 服务失败不能视为演示与指令不一致。
        print(model, str(error))
```

省略 `image_urls` 即可发送纯文本。图片支持 HTTPS URL 或 JPEG/PNG data URL；
本地图片应先通过 `image_data_url` 编码。多张图片按调用者提供的顺序发送。
首帧提示词和裁决由 InstructionConsistencyFilter 实现：`models` 中列出的每个模型都会调用一次，
模型数量不限；多模型意见冲突时判为 uncertain，默认保留。接口使用单个 Bearer API Key。
`model` 必须是非空且不含空白字符的模型名。

请求体是 OpenAI Chat Completions 格式：`{"model", "messages": [{"role": "user", "content": ...}], "stream": false}`，
其中 `content` 在带图片时是一个列表（`{"type": "text", "text": ...}` 与
`{"type": "image_url", "image_url": {"url": ...}}`），不带图片时直接是提示词字符串。
响应须含 `choices[0].message.content`（非空字符串）和 `choices[0].finish_reason`（必须是 `stop`），
可选的 `id` 须为字符串。

每次 `chat` 只发送一次请求，不自动重试；并发、限流、缓存与重试预算由调用方负责。
HTTP 错误、网络异常、空响应、格式错误和非 `stop` 结束的响应会抛出 `VLMError`。
错误消息不包含服务响应正文、密钥或请求内容；客户端拒绝重定向，避免转发鉴权信息。

完整的运行步骤见[端到端示例](../tutorial.zh.md)。
