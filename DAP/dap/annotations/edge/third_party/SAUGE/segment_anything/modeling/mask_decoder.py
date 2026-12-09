# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn
from torch.nn import functional as F

from typing import List, Tuple, Type

from .common import LayerNorm2d


class MaskDecoder(nn.Module):
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs

        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            activation(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )

        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )

        self.mask_decoder_output = None
        self.mask_decoder_output_embedding = None

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
        )
        # Select the correct mask or masks for output
        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)
        masks = masks[:, mask_slice, :, :]
        self.mask_decoder_output = masks
        iou_pred = iou_pred[:, mask_slice]

        # Prepare output
        return masks, iou_pred

    def forward_aligned(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode flattened (image, prompt) rows without repeating images."""
        masks, iou_pred = self.predict_masks_aligned(
            image_embeddings,
            image_pe,
            sparse_prompt_embeddings,
            dense_prompt_embeddings,
        )
        mask_slice = slice(1, None) if multimask_output else slice(0, 1)
        masks = masks[:, mask_slice, :, :]
        self.mask_decoder_output = masks
        return masks, iou_pred[:, mask_slice]

    def forward_aligned_embedding(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        *, image_prompt_repeats: int = 1,
    ) -> torch.Tensor:
        """Decode aligned prompts and return only the decoder embedding.

        This path is used by SAUGE, which consumes the upscaled decoder
        embedding and does not use the decoded masks or IoU predictions.
        Skipping those outputs avoids materializing tensors at the original
        image resolution.

        Args:
          image_embeddings: Image encoder outputs, one row per prompt.
          image_pe: Positional encoding for the image embeddings.
          sparse_prompt_embeddings: Point or box prompt embeddings.
          dense_prompt_embeddings: Dense prompt embeddings.
          image_prompt_repeats: Number of consecutive identical initial image
            rows per image, provided only by the point-only batch predictor.

        Returns:
          The upscaled mask-decoder embedding for each prompt row.
        """
        can_share = (
            image_prompt_repeats > 1 and not torch.is_grad_enabled()
            and image_embeddings.is_cuda and image_embeddings.dtype == torch.float32
            and not torch.is_autocast_enabled()
        )
        shared_options = {"image_prompt_repeats": image_prompt_repeats} if can_share else {}
        _, src = self._run_aligned_transformer(
            image_embeddings,
            image_pe,
            sparse_prompt_embeddings,
            dense_prompt_embeddings,
            skip_final_token_attention=True,
            **shared_options,
        )
        # The final embedding has twice as many elements as src. At >=2^31
        # elements the installed PyTorch/cuDNN deconvolution produced different
        # outputs for identical inputs depending on retained allocator state.
        # Partition only that oversized operator, not the transformer/model.
        if src.is_cuda and src.numel() * 2 >= 2**31 and not torch.is_grad_enabled():
            from dap.annotations.edge.operator_kernels import large_decoder_upscale
            upscaled_embedding = large_decoder_upscale(self.output_upscaling, src)
        else:
            upscaled_embedding = self.output_upscaling(src)
        self.mask_decoder_output_embedding = upscaled_embedding
        return upscaled_embedding

    def predict_masks_aligned(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the decoder with one image embedding per prompt row."""
        hs, src = self._run_aligned_transformer(
            image_embeddings,
            image_pe,
            sparse_prompt_embeddings,
            dense_prompt_embeddings,
        )
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]
        batch_size, channels, height, width = src.shape
        upscaled_embedding = self.output_upscaling(src)
        hyper_in = torch.stack(
            [
                self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
                for i in range(self.num_mask_tokens)
            ],
            dim=1,
        )
        batch_size, channels, height, width = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(batch_size, channels, height * width)).view(
            batch_size, -1, height, width
        )
        self.mask_decoder_prompt_embedding = hyper_in
        self.mask_decoder_output_embedding = upscaled_embedding
        return masks, self.iou_prediction_head(iou_token_out)

    def _run_aligned_transformer(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        *,
        skip_final_token_attention: bool = False,
        image_prompt_repeats: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the shared transformer part of an aligned decoder call."""
        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)
        if image_embeddings.shape[0] != tokens.shape[0]:
            raise ValueError(
                "aligned SAM decoder expects one image embedding per prompt row: "
                f"images={image_embeddings.shape[0]} prompts={tokens.shape[0]}"
            )
        src = image_embeddings + dense_prompt_embeddings
        if image_pe.shape[0] == 1:
            pos_src = image_pe.expand(image_embeddings.shape[0], -1, -1, -1)
        elif image_pe.shape[0] == image_embeddings.shape[0]:
            pos_src = image_pe
        else:
            raise ValueError(
                "aligned SAM decoder expects image_pe batch 1 or matching image batch: "
                f"image_pe={image_pe.shape[0]} images={image_embeddings.shape[0]}"
            )
        _, _, height, width = src.shape
        if skip_final_token_attention:
            # The final token-to-image attention changes only hs, which the
            # embedding-only path discards. It cannot affect transformed_src.
            hs, transformed_src = self.transformer(
                src, pos_src, tokens, skip_final_token_attention=True,
                **({"image_prompt_repeats": image_prompt_repeats} if image_prompt_repeats > 1 else {}),
            )
        else:
            hs, transformed_src = self.transformer(src, pos_src, tokens)
        if transformed_src.ndim == 3:
            transformed_src = transformed_src.transpose(1, 2).reshape(
                image_embeddings.shape[0], image_embeddings.shape[1], height, width
            )
        elif transformed_src.shape != src.shape:
            raise ValueError(
                "aligned SAM decoder returned an unexpected image representation: "
                f"expected 3D or {tuple(src.shape)}, got {tuple(transformed_src.shape)}"
            )
        return hs, transformed_src

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens
        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
        self.mask_decoder_prompt_embedding = hyper_in
        self.mask_decoder_output_embedding = upscaled_embedding
        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)
        return masks, iou_pred


# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x
