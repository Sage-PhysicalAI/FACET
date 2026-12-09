"""Lazy, local-checkpoint-only SAM3 segmentation for Check 2."""

from pathlib import Path
import numpy as np


class SAM3Segmenter:
    def __init__(self, cfg):
        import torch

        path = Path(cfg["model_path"])
        if not path.exists():
            raise FileNotFoundError(f"SAM3 local checkpoint missing: {path}")
        self.cfg = cfg
        self.torch = torch
        self.device = cfg["device"]
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if cfg["backend"] == "official":
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            checkpoint = path / "sam3.pt" if path.is_dir() else path
            if not checkpoint.is_file():
                raise FileNotFoundError(f"SAM3 checkpoint missing: {checkpoint}")
            self.model = build_sam3_image_model(
                checkpoint_path=str(checkpoint), device=self.device, load_from_HF=False
            )
            self.processor = Sam3Processor(
                self.model, device=self.device, confidence_threshold=cfg["threshold"]
            )
        else:
            from transformers import Sam3Model, Sam3Processor

            self.processor = Sam3Processor.from_pretrained(
                str(path), local_files_only=True
            )
            self.model = Sam3Model.from_pretrained(str(path), local_files_only=True).to(
                self.device
            )
        self.model.eval()

    def segment(self, rgb):
        from PIL import Image

        with self.torch.inference_mode():
            image = Image.fromarray(rgb)
            if self.cfg["backend"] == "official":
                state = self.processor.set_image(image)
                result = self.processor.set_text_prompt(
                    state=state, prompt=self.cfg["prompt"]
                )
                # Official processor calls the resized sigmoid probabilities
                # masks_logits; apply the configured threshold explicitly.
                masks = result["masks_logits"] > self.cfg["mask_threshold"]
            else:
                inputs = self.processor(
                    images=image, text=self.cfg["prompt"], return_tensors="pt"
                ).to(self.device)
                outputs = self.model(**inputs)
                result = self.processor.post_process_instance_segmentation(
                    outputs,
                    threshold=self.cfg["threshold"],
                    mask_threshold=self.cfg["mask_threshold"],
                    target_sizes=inputs["original_sizes"].tolist(),
                )[0]
                masks = result.get("masks")
        if masks is None or len(masks) == 0:
            return np.zeros(rgb.shape[:2], dtype=bool)
        masks = masks.detach().cpu().numpy()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3 or masks.shape[1:] != rgb.shape[:2]:
            raise ValueError(f"Unexpected SAM3 mask shape: {masks.shape}")
        return np.any(masks.astype(bool), axis=0)
