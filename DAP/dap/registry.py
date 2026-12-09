"""Node definitions: scheduling shape, parameter rules and output contract.

Shared orchestration reads these declarations instead of naming nodes. Behaviour
that cannot be declared is referenced as a ``module:function`` path that lives in
the node's own package, so model code is imported only in runtimes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Rules = Callable[[dict[str, Any]], None]


def camera_feature_key(camera: str, namespace: str) -> str:
    """Return the key of a per-camera feature published under ``namespace``."""
    return camera.replace(".images.", f".{namespace}.", 1)


@dataclass(frozen=True)
class NodeDefinition:
    """Declare one annotation node without importing its backend."""

    name: str
    work_kind: str
    """``video_file`` for physical-video tasks, ``episode_camera`` or ``episode`` otherwise."""
    implementation: str
    defaults: dict[str, Any]
    required: tuple[str, ...] = ()
    schema_version: str = "1"
    # --- parameters ---
    rules: Rules | None = None
    """Node-specific checks of the merged parameter values; raise ``ValueError``."""
    required_unless: tuple[str, Any, tuple[str, ...]] | None = None
    """``(parameter, value, reduced required)``: fewer inputs when a parameter selects a mode."""
    # --- task shape ---
    episode_kind: str = "episode_camera"
    """Kind of a task that is not a whole video file."""
    work_contract: str = "episode-camera"
    """Identity contract of episode tasks."""
    receipt_contract: str = ""
    """Work contract recorded in accepted receipts of file-group tasks."""
    one_span_per_episode: bool = False
    """The reader needs exactly one data span and one video span per episode."""
    needs_task_text: bool = False
    """``meta/tasks.parquet`` is a required input."""
    task_text_in_identity: bool = False
    """The pinned task text belongs to the task identity when the file exists."""
    source_adapters: tuple[str, ...] = ("row_mapping",)
    """Dataset-level ``source`` declarations that map data rows to video frames."""
    multi_view: bool = False
    """``camera_keys`` lists every view of a task, the primary view first."""
    camera_selection: str = ""
    """``module:function`` ``(params, cameras, dataset_key)`` returning the cameras to plan."""
    single_video_span: bool = False
    """Each episode must occupy one physical video."""
    stage_all_spans: bool = False
    """Pin the videos of every episode that crosses a planned file."""
    encode_spans_separately: bool = False
    """Encode each physical span of an episode as its own fragment."""
    file_planner: str = ""
    """Module providing ``file_tasks``/``split_file_tasks`` for file-group nodes."""
    # --- execution ---
    episode_runner: str = ""
    """``module:function`` ``(worker, task)`` executing a whole-episode task."""
    camera_runner: str = ""
    """``module:function`` ``(worker, task, source, output)`` executing prepared camera tasks."""
    receipt_check: str = ""
    """``module:function`` ``(task, receipt)`` validating a reused receipt."""
    receipt_fields: tuple[str, ...] = ()
    """Task fields copied into accepted receipts."""
    fragment_kinds: tuple[str, ...] = ("video", "selection_report")
    """Artifact kinds one video fragment must produce."""
    # --- output layout ---
    namespaces: tuple[str, ...] = ()
    """Output namespaces when they differ from the node name."""
    optional_namespace: tuple[str, str] | None = None
    """``(boolean parameter, namespace)``: the namespace is published only while true."""
    feature_is_camera: bool = False
    """The output feature key equals the camera key."""
    report_suffix: str = ".selection.json"
    """Suffix of the report published beside each video."""
    shared_leaf: bool = False
    """All selected episodes of a dataset publish one leaf file together."""
    leaf_path: str = ""
    """Dataset-relative path of that leaf."""
    # --- worker resources and pinned sources ---
    gpus_per_worker: tuple[int, int | None] = (0, 1)
    sources: tuple[str, ...] = ()
    """Third-party source trees the node verifies before loading models."""
    source_overrides: dict[str, str] = field(default_factory=dict)
    """Source tree mapped to the parameter that relocates it."""
    source_env: dict[str, str] = field(default_factory=dict)
    """Source tree mapped to the environment variable that relocates it."""
    sources_unless: tuple[str, Any] | None = None
    """``(parameter, value)`` for which no model source is needed."""
    extra_code: tuple[str, ...] = ()
    """Further ``dap``-relative sources bound into the node's computation identity."""
    # --- publication ---
    publisher: str = ""
    """Module whose ``publish`` commits the node's own file layout."""
    publishes_partial_groups: bool = False
    """The node publishes group members before the whole group is delivered."""
    group_cleanup: str = ""
    """``module:function`` ``(store, publisher, group, receipt)`` releasing a delivered file group."""
    video_assembly: str = ""
    """``module:function`` ``(store, catalog, receipts, root, published)`` selecting videos to publish."""
    report_merge: str = ""
    """``module:function`` ``(report, payloads, metadata, video_info, path)`` merging per-video reports."""
    table_layout: str = "dense"
    """``dense`` tables align with source rows; ``sparse`` tables hold sampled rows."""
    annotation: str = ""
    """``module:function`` ``(annotation, namespace, coverage, qualities)`` describing published tables."""
    copies_source_metadata: bool = True
    """Whether source metadata files are delivered beside the tables."""
    default_feature: str = ""
    """``module:function`` ``()`` describing features the node adds without an artifact declaration."""
    validate_output: str = ""
    """``module:function`` ``(path)`` validating an assembled table before delivery."""
    task_manifest: str = ""
    """Schema name of the ``meta/task.json`` manifest published beside the tables."""
    leaf_merge: str = ""
    """``module:function`` ``(parts, output)`` merging episode leaves of a shared output file."""
    # --- video outputs ---
    video_info: str = ""
    """``module:function`` ``(info, context)`` describing a video node's features and annotation."""
    episode_metadata: str = ""
    """How ``meta/episodes`` shards are rewritten: ``selected_columns`` or ``masked_columns``."""
    metadata_prefixes: tuple[str, ...] = ()
    """Source metadata delivered beside videos; empty means every file."""
    publishes_index_tables: bool = True
    """Whether row-aligned index tables are materialized for touched data shards."""
    tolerates_reassembly: bool = False
    """A reassembled video may replace an older byte sequence of the same unit."""
    catalog_report: str = ""
    """``module:function`` ``(store, files, namespace, source, scratch)`` adding a dataset-level report."""

    def validate(self, params: dict[str, Any]) -> None:
        """Reject unknown, missing or malformed parameters before dispatch."""
        if not isinstance(params, dict):
            raise ValueError(f"{self.name}.params must be a mapping")
        unknown = set(params) - set(self.defaults) - set(self.required)
        required = self.required
        if self.required_unless and params.get(self.required_unless[0]) == self.required_unless[1]:
            required = self.required_unless[2]
        missing = set(required) - set(params)
        if unknown or missing:
            raise ValueError(f"{self.name} parameters: unknown={sorted(unknown)}, missing={sorted(missing)}")
        values = {**self.defaults, **params}
        for key, value in values.items():
            default = self.defaults.get(key)
            numeric_float = isinstance(default, float) and type(value) in {int, float}
            if default is not None and type(value) is not type(default) and not numeric_float:
                raise ValueError(f"{self.name}.{key} must be {type(default).__name__}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{self.name}.{key} must be finite")
        for key in ("batch_size", "flow_cap"):
            if key in values and values[key] <= 0:
                raise ValueError(f"{self.name}.{key} must be positive")
        for key in required:
            if not isinstance(values[key], str) or not values[key].strip():
                raise ValueError(f"{self.name}.{key} must be a nonempty string")
        for key in ("jpeg_quality",):
            if key in values and not 1 <= values[key] <= 100:
                raise ValueError(f"{key} must be between 1 and 100")
        for key in ("sample_fps", "input_size", "rows_per_part", "agent_timeout"):
            if key in values and values[key] <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("prefetch", "writer_queue_batches", "prefetch_frames"):
            if key in values and values[key] < 0:
                raise ValueError(f"{key} must be nonnegative")
        if "confidence_threshold" in values and not 0 <= values["confidence_threshold"] <= 1:
            raise ValueError("confidence_threshold must be between zero and one")
        if self.rules is not None:
            self.rules(values)

    def feature_key(self, camera: str) -> str:
        """Return the output feature key of one camera."""
        return camera if self.feature_is_camera else camera_feature_key(camera, self.name)

    def output_namespaces(self, params: dict[str, Any]) -> list[str]:
        """List the mandatory namespaces this node writes for a parameter set."""
        if self.namespaces:
            return [*self.namespaces]
        name, namespace = self.optional_namespace or (None, None)
        if namespace is None or not params.get(name, True):
            return [self.name]
        return [self.name, namespace]


def _optical_flow(values: dict[str, Any]) -> None:
    if not 0 <= values["crf"] <= 51:
        raise ValueError("optical_flow.crf must be between 0 and 51")


def _feature_rules(patch_size: int) -> Rules:
    def rules(values: dict[str, Any]) -> None:
        if (not 2 <= values["sample_fps"] <= 30 or not 224 <= values["input_size"] <= 448
                or values["input_size"] % patch_size):
            raise ValueError("Feature sample FPS/input geometry is outside the supported model contract")
        if values["prefetch_batches"] <= 0:
            raise ValueError("prefetch_batches must be positive")

    return rules


def _normal(values: dict[str, Any]) -> None:
    if (not 1 <= values["keyframe_interval"] <= 30 or values["dtype"] not in {"bf16", "fp32"}
            or values["focal"] <= 0):
        raise ValueError("Invalid normal encoding/model parameters")


def _edge(values: dict[str, Any]) -> None:
    if not 0 <= values["threshold"] <= 1:
        raise ValueError("Invalid edge encoding/model parameters")
    if (values["blur_kernel"] <= 0 or values["blur_kernel"] % 2 == 0
            or min(values["points_per_side"], values["points_per_batch"], values["writer_queue_size"],
                   values["encoder_threads"]) <= 0
            or not 0 <= values["crf"] <= 51):
        raise ValueError("Invalid edge batch/codec parameters")


def _keyframe(values: dict[str, Any]) -> None:
    if values['tail_label_policy'] not in {'unmatched', 'extend_last'}:
        raise ValueError('keyframe.tail_label_policy must be unmatched or extend_last')
    if values['tail_label_policy'] == 'extend_last' and values['frame_count_source'] != 'container':
        raise ValueError('keyframe.tail_label_policy extend_last requires frame_count_source: container')
    if values['frame_count_source'] not in {'spans', 'container'}:
        raise ValueError('keyframe.frame_count_source must be spans or container')
    if values['video_decoder'] not in {'opencv', 'pyav'}:
        raise ValueError('keyframe.video_decoder must be opencv or pyav')
    parts = values["primary_camera"].split(".")
    if (len(parts) != 3 or parts[:2] != ["observation", "images"] or not parts[2]
            or any(character.isspace() for character in parts[2])):
        raise ValueError("keyframe.primary_camera must be a full RGB feature key: observation.images.<camera>")
    cameras = values['camera_keys'] or [values['primary_camera']]
    if (len(cameras) not in {1, 3} or any(not isinstance(camera, str) or
            len(camera.split('.')) != 3 or not camera.startswith('observation.images.') or
            not camera.rsplit('.', 1)[-1] for camera in cameras) or len(set(cameras)) != len(cameras)
            or cameras[0] != values['primary_camera']):
        raise ValueError('keyframe.camera_keys must be one view or main/left_wrist/right_wrist, primary first')
    if not values['flora_profile'].strip():
        raise ValueError('keyframe.flora_profile must be a nonempty Flora profile name')
    if not values['flora_captioner_revision'].strip():
        raise ValueError('keyframe.flora_captioner_revision must be a nonempty pinned revision')
    if type(values['flora_sample_stride']) is not int or values['flora_sample_stride'] < 1:
        raise ValueError('keyframe.flora_sample_stride must be a positive integer')


def _calibration(values: dict[str, Any]) -> None:
    from dap.annotations.robot_camera_calibration.adapters import validate as validate_adapter

    if values["pose_validation"] not in {"enforce", "report_only"}:
        raise ValueError("Calibration pose_validation must be enforce or report_only")
    if values["parameters_format"] not in {"directory", "tar"}:
        raise ValueError("Calibration parameters_format must be directory or tar")
    validate_adapter(values)
    if values["auto_init_review_objective"] < .65:
        raise ValueError("auto_init_review_objective must be >= 0.65")
    if values["samples"] < 6 or values["samples"] % 2 or min(values["iterations"], values["search_generations"]) < 1:
        raise ValueError("Calibration requires even samples >= 6 and positive iterations")
    if min(values["translation_bound"], values["rotation_bound"]) <= 0 or values["video_frames"] < -1:
        raise ValueError("Invalid calibration search bounds or video limit")
    if any(not 0 < values[key] < 1 for key in ("threshold", "min_iou", "min_valid_iou")):
        raise ValueError("Calibration thresholds must be strictly between 0 and 1")


def _instance(values: dict[str, Any]) -> None:
    if not 0 <= values["SAM31_NEW_DET_THRESH"] <= 1:
        raise ValueError("instance_segmentation.SAM31_NEW_DET_THRESH must be between 0 and 1")
    if values["VLM_NUM_FRAMES"] <= 0:
        raise ValueError("instance_segmentation.VLM_NUM_FRAMES must be positive")
    if not 1 <= values["VLM_MAX_OBJECTS"] <= 14:
        raise ValueError("instance_segmentation.VLM_MAX_OBJECTS must be between 1 and 14")
    if values["inventory_prompt"] is not None and (
            not isinstance(values["inventory_prompt"], str) or not values["inventory_prompt"].strip()):
        raise ValueError("instance_segmentation.inventory_prompt must be a nonempty string")
    if values["task_granularity"] not in {"episode_camera", "episode"}:
        raise ValueError("Instance task_granularity must be episode_camera or episode")
    if not 0 <= values["SAM31_CHUNK_OVERLAP"] < values["SAM31_CHUNK_LENGTH"]:
        raise ValueError("Tracking chunk overlap must be smaller than chunk length")


DEFAULT_STATE_COLUMNS = {
    "left_joint": "states.left_joint.position",
    "right_joint": "states.right_joint.position",
    "left_gripper": "states.left_gripper.position",
    "right_gripper": "states.right_gripper.position",
}
FEATURE_DEFAULTS = {"sample_fps": 2.0, "sample_all_frames": False, "batch_size": 32, "input_size": 448, "rows_per_part": 16384, "prefetch_batches": 2}
FEATURE_REQUIRED = ("model", "model_revision", "patch_vq_model", "patch_vq_revision")
CALIBRATION_SOURCES = ("easyhec_root", "nvdiffrast_root", "sam3_root", "sam3_checkpoint", "sam3_python", "model_revision")

NODES = {
    "optical_flow": NodeDefinition(
        "optical_flow", "video_file", "dap.annotations.optical_flow.annotator:OpticalFlowAnnotator",
        {"batch_size": 8, "flow_cap": 16.0, "crf": 23}, ("model", "model_revision"),
        rules=_optical_flow, single_video_span=True, video_info="dap.annotations.optical_flow.publication:describe_info",
        episode_metadata="selected_columns"),
    "depth": NodeDefinition(
        "depth", "video_file", "dap.annotations.depth.annotator:DepthAnnotator", {}, ("model_revision",),
        stage_all_spans=True, fragment_kinds=("depth_segment",), sources=("Depth-Anything-3",),
        source_env={"Depth-Anything-3": "DA3_REPO"}, video_assembly="dap.annotations.depth.assembly:assemble_depth",
        extra_code=("annotations/depth/schema.py",), video_info="dap.annotations.depth.publication:describe_info",
        episode_metadata="selected_columns", tolerates_reassembly=True),
    "normal": NodeDefinition(
        "normal", "video_file", "dap.annotations.normal.annotator:NormalAnnotator",
        {"batch_size": 1, "dtype": "bf16", "processing_res": 0, "seed": 0,
         "focal": 600.0, "keyframe_interval": 16, "prefetch": 0, "writer_queue_batches": 0,
         "fuse_lora": True, "vae_flex": True},
        ("base_model", "weights_dir", "model_revision"),
        rules=_normal, feature_is_camera=True, report_suffix=".normal.json", encode_spans_separately=True,
        fragment_kinds=("video", "normal_report"),
        report_merge="dap.annotations.normal.publication:merge_fragment_reports",
        video_info="dap.annotations.normal.publication:describe_info", episode_metadata="masked_columns",
        catalog_report="dap.annotations.normal.publication:run_report"),
    "edge": NodeDefinition(
        "edge", "video_file", "dap.annotations.edge.annotator:EdgeAnnotator",
        {"batch_size": 4, "prefetch_frames": 56, "writer_queue_size": 4,
         "crf": 26, "encoder_threads": 4, "threshold": .4,
         "blur_kernel": 5, "points_per_side": 8, "points_per_batch": 64, "tf32": True},
        ("sauge_root", "sam_ckpt", "sauge_ckpt", "matched_ckpt", "model_revision"),
        rules=_edge, feature_is_camera=True, encode_spans_separately=True,
        video_info="dap.annotations.edge.publication:describe_info", episode_metadata="selected_columns",
        metadata_prefixes=("meta/episodes/",), publishes_index_tables=False),
    "keyframe": NodeDefinition(
        "keyframe", "episode_camera", "dap.annotations.keyframe.annotator:KeyframeAnnotator",
        {"camera_keys": [], "frame_count_source": "spans", "video_decoder": "opencv",
         "require_complete_coverage": False, "tail_label_policy": "unmatched",
         "flora_profile": "yam",
         "flora_captioner_revision": "fef0bbfe11829ca7f3539d58da7a6a2c2f109dc6",
         "flora_sample_stride": 8,
         "flora_revision": "114a1076f70eb53f4a58ac045505db3087e79347",
         "flora_base_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
         "flora_adapter_sha256": "1d80fe544e4cd1a7ff6b0ea4be71e988972408dab81d4c8af72e3a628739d6c3",
         "agent_timeout": 600},
        ("primary_camera", "model_revision"), rules=_keyframe,
        one_span_per_episode=True, task_text_in_identity=True, source_adapters=("time_policy",), multi_view=True,
        camera_selection="dap.annotations.keyframe.planning:select_cameras",
        shared_leaf=True, leaf_path="meta/subtasks_flora/chunk-000/file-000.parquet",
        leaf_merge="dap.annotations.keyframe.subtasks:merge_subtasks", gpus_per_worker=(2, None)),
    "dinov2": NodeDefinition(
        "dinov2", "episode_camera", "dap.annotations.dinov2.annotator:DinoV2Annotator", dict(FEATURE_DEFAULTS), FEATURE_REQUIRED,
        rules=_feature_rules(14), one_span_per_episode=True, needs_task_text=True, table_layout="sparse",
        validate_output="dap.annotations.dinov2.publication:validate_output", copies_source_metadata=False,
        extra_code=("annotations/visual_features",)),
    "clip": NodeDefinition(
        "clip", "episode_camera", "dap.annotations.clip.annotator:ClipAnnotator", dict(FEATURE_DEFAULTS), FEATURE_REQUIRED,
        rules=_feature_rules(16), one_span_per_episode=True, needs_task_text=True, table_layout="sparse",
        validate_output="dap.annotations.clip.publication:validate_output", copies_source_metadata=False,
        extra_code=("annotations/visual_features",)),
    "instance_segmentation": NodeDefinition(
        "instance_segmentation", "episode_camera", "dap.annotations.instance_segmentation.annotator:InstanceSegmentationAnnotator",
        {"task_granularity": "episode_camera", "jpeg_quality": 95, "reid": True, "SAM31_MAX_INSTANCES_PER_PROMPT": 6,
         "SAM31_MULTIPLEX_COUNT": 16, "SAM31_GROUNDING_BATCH_SIZE": 2, "SAM31_NEW_DET_THRESH": .65, "SAM3_MIN_AREA": 350,
         "TRACK_MIN_DURATION_SEC": .25, "SHORT_TRACK_SCORE": .75, "SHORT_TRACK_MEDIAN_AREA": 350,
         "SAM31_OUTPUT_PROB_THRESH": .5, "SAM31_SEED_SEARCH_FRAMES": 12, "SAM31_SEED_SEARCH_STRIDE": 2,
         "SAM31_CHUNK_LENGTH": 512, "SAM31_CHUNK_OVERLAP": 64, "VLM_NUM_FRAMES": 12, "VLM_IMAGE_MAX_SIDE": 1024,
         "VLM_MAX_NEW_TOKENS": 256, "inventory_prompt": None, "VLM_MAX_OBJECTS": 10},
        ("model_revision",), rules=_instance,
        receipt_contract="instance_segmentation-episode-camera",
        publisher="dap.annotations.instance_segmentation.publication",
        publishes_partial_groups=True, group_cleanup="dap.annotations.instance_segmentation.camera_publication:cleanup_group",
        default_feature="dap.annotations.instance_segmentation.schema:feature_info",
        task_manifest="anno_sam_prompt_task",
        annotation="dap.annotations.instance_segmentation.publication:describe_annotation",
        file_planner="dap.annotations.instance_segmentation.planning",
        episode_runner="dap.annotations.instance_segmentation.episode_execution:execute_episode",
        camera_runner="dap.annotations.instance_segmentation.episode_execution:annotate_cameras",
        receipt_check="dap.annotations.instance_segmentation.receipts:validate_camera_receipt",
        receipt_fields=("cameras", "data_paths", "publication_data_paths", "file_group_id"),
        optional_namespace=("reid", "instance_segmentation_reid"), sources=("sam3",)),
    "robot_camera_calibration": NodeDefinition(
        "robot_camera_calibration", "episode", "dap.annotations.robot_camera_calibration.annotator:RobotCameraCalibrationAnnotator",
        {"samples": 14, "prompt": "robot arm", "threshold": .4, "translation_bound": .25, "rotation_bound": 25.0,
         "search_generations": 50, "iterations": 400, "seed": 0, "min_iou": .65, "min_valid_iou": .80,
         "enforce_quality": False, "pose_validation": "report_only", "video_frames": -1, "publish_diagnostics": True,
         "auto_init_review_objective": .85,
         "method": "silhouette_fit", "robot": "yam_scene", "intrinsics": "episode_json",
         "scene": "", "mesh_dir": "", "scene_camera": "top", "calibration_json": "", "calibration_topics": {},
         "episode_id": "episode_index", "state_columns": dict(DEFAULT_STATE_COLUMNS), "expect_info": {},
         "parameters_root": "", "parameters_format": "directory",
         "parameters_path": "{task}/source_parameters/episode_{source_episode_id}/parameters/camera",
         "source_episode_column": "source.episode_id",
         "urdf": "", "mesh_archive": "", "pad_sites": "",
         "parameters_manifest": "", "parameters_manifest_sha256": "", "source_files": [],
         "state_column": "observation.state", "feature_info": {}},
        CALIBRATION_SOURCES, rules=_calibration,
        episode_kind="episode", work_contract="episode", receipt_contract="robot_camera_calibration-episode",
        file_planner="dap.annotations.robot_camera_calibration.planning",
        publisher="dap.annotations.robot_camera_calibration.publication",
        annotation="dap.annotations.robot_camera_calibration.publication:describe_annotation", copies_source_metadata=False,
        receipt_fields=("cameras", "data_path", "file_group_id"),
        namespaces=("camera_calibration", "ee_calibration"),
        sources=("sam3", "simple-easyhec", "nvdiffrast"),
        source_overrides={"sam3": "sam3_root", "simple-easyhec": "easyhec_root", "nvdiffrast": "nvdiffrast_root"},
        sources_unless=("method", "source_export"),
        required_unless=("method", "source_export", ("model_revision",))),
}
VIDEO_NODES = frozenset(name for name, item in NODES.items() if item.work_kind == "video_file")


def declared(name: str | None) -> NodeDefinition | None:
    """Return the definition of a node name, or ``None`` for absent or unknown names."""
    return NODES.get(name) if isinstance(name, str) else None


def definition(name: str) -> NodeDefinition:
    """Return an executable node definition, rejecting unknown node names."""
    try:
        return NODES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown annotation node {name!r}; available: {', '.join(NODES)}") from exc


def load(path: str) -> Any:
    """Import the object named by a ``module:function`` declaration."""
    import importlib

    module, _, attribute = path.partition(":")
    loaded = importlib.import_module(module)
    return getattr(loaded, attribute) if attribute else loaded
