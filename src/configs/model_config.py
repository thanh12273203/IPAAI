import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .data_config import DataConfig
from .serialization import JsonConfig


@dataclass(frozen=True)
class ModelConfig(JsonConfig):
    """
    Configure image features and the temporal BEV encoder for BEVFormer-Lite.

    Parameters
    ----------
    model_dim : int
        Common FPN channel count; defaults to 128.
    backbone_checkpoint : str, optional
        Explicit local ResNet state dictionary, optionally ImageNet pretrained.
        None means scratch initialization. No weights are downloaded implicitly.
    backbone_weights : str, optional
        Explicit ImageNet weight identifier; None avoids automatic downloads.
    query_init_std : float
        Initial object-query spread; 1.0 matches the official embedding default.
    head_hidden_layers : int
        Hidden layers in each classification and regression prediction branch.
    freeze_batch_norm : bool
        Keep backbone BatchNorm running statistics fixed, including in train mode.
        Affine parameters remain trainable. Defaults to False for scratch runs.
    num_attention_heads : int
        Attention heads dividing the shared channel width.
    num_sampling_points : int
        Temporal samples per head/source.
    num_spatial_sampling_points : int
        Total spatial samples per scale/head, divisible by reference heights.
    use_camera_embeddings : bool
        Add learned camera identity embeddings to image features.
    use_level_embeddings : bool
        Add learned pyramid-level embeddings to image features.
    use_can_bus_embedding : bool
        Add an embedding of caller-supplied CAN-bus `[B, 18]` signals. Disabled
        by default because the dataset does not yet provide those signals.
    num_reference_heights : int
        Reference heights per BEV pillar.
    attention_chunk_size : int, optional
        Maximum queries processed per attention chunk.
    bev_shape : Tuple[int, int]
        BEV rows and columns.
    bev_range : Tuple[float, ...]
        Ego-frame xmin, ymin, xmax, ymax in meters.
    reference_height_range : Tuple[float, float]
        Lower and upper pillar-height bounds in meters.
    detach_history : bool
        Baseline history detachment policy.
    num_encoder_layers : int
        Temporal/spatial/feed-forward layers; defaults to one.
    ffn_dim : int
        Feed-forward hidden width; defaults to 512.
    encoder_dropout : float
        Dropout probability for residual updates and the feed-forward network.
    num_object_queries : int
        Learned detection slots; defaults to 300.
    num_decoder_layers : int
        Independently parameterized refinement layers; defaults to three.
    num_decoder_heads : int
        Self/cross attention heads dividing `model_dim`.
    num_decoder_points : int
        Deformable samples per head on the single BEV level.
    decoder_ffn_dim : int
        Decoder feed-forward hidden width.
    decoder_dropout : float
        Decoder attention and feed-forward dropout probability.
    box_z_range : Tuple[float, float]
        Ego-frame z bounds for target normalization, independent of pillar heights.
    detection_score_threshold : float
        Minimum sigmoid class score retained at inference.
    max_detections : int
        Maximum query/class pairs retained per frame, without NMS.

    Notes
    -----
    This stage uses C4/C5 at strides 16/32, top-down nearest-neighbor fusion,
    and a stride-two convolution on P5 to form P6. The compact detector uses
    target v1 boxes without velocity.
    """

    model_dim: int = 128
    backbone_checkpoint: Optional[str] = None
    freeze_batch_norm: bool = False
    backbone: str = 'resnet18'
    backbone_weights: Optional[str] = None
    query_init_std: float = 1.0
    head_hidden_layers: int = 2
    fpn_variant: str = 'c4_c5_topdown_p6_conv'
    num_attention_heads: int = 8
    num_sampling_points: int = 4
    num_spatial_sampling_points: int = 8
    use_camera_embeddings: bool = True
    use_level_embeddings: bool = True
    use_can_bus_embedding: bool = False
    num_reference_heights: int = 4
    attention_chunk_size: Optional[int] = 512
    bev_shape: Tuple[int, int] = (100, 100)
    bev_range: Tuple[float, ...] = (-51.2, -51.2, 51.2, 51.2)
    reference_height_range: Tuple[float, float] = (-5.0, 3.0)
    detach_history: bool = True
    sca_variant: str = 'cyclic_height_points_camera_mean'
    tsa_variant: str = 'aligned_history_current_separate_softmax_mean'
    num_encoder_layers: int = 1
    ffn_dim: int = 512
    encoder_dropout: float = 0.1
    position_variant: str = 'learned_row_column_sum'
    num_object_queries: int = 300
    num_decoder_layers: int = 3
    num_decoder_heads: int = 8
    num_decoder_points: int = 4
    decoder_ffn_dim: int = 512
    decoder_dropout: float = 0.1
    box_z_range: Tuple[float, float] = (-5.0, 3.0)
    box_encoding: str = 'ego_xyz_logwlh_sincos_v1'
    detection_variant: str = 'deformable_xy_iterative_xyz_v1'
    detection_score_threshold: float = 0.1
    max_detections: int = 300

    def __post_init__(self) -> None:
        for name in ('bev_shape', 'bev_range', 'reference_height_range', 'box_z_range'):
            object.__setattr__(self, name, tuple(getattr(self, name)))

        for name in (
            'num_attention_heads',
            'num_sampling_points',
            'num_spatial_sampling_points',
            'num_reference_heights',
            'num_encoder_layers',
            'ffn_dim',
            'num_object_queries',
            'num_decoder_layers',
            'num_decoder_heads',
            'num_decoder_points',
            'decoder_ffn_dim',
            'max_detections'
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"`{name}` must be a positive integer.")

        if self.num_spatial_sampling_points % self.num_reference_heights:
            raise ValueError("Spatial sampling points must be divisible by reference heights.")

        for name in ('use_camera_embeddings', 'use_level_embeddings', 'use_can_bus_embedding'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"`{name}` must be Boolean.")

        if not math.isfinite(self.decoder_dropout) or not 0 <= self.decoder_dropout < 1:
            raise ValueError("`decoder_dropout` must be finite and in `[0, 1)`.")
        if not math.isfinite(self.detection_score_threshold) or not 0 <= self.detection_score_threshold <= 1:
            raise ValueError("Detection threshold must be in `[0, 1]`.")
        if len(self.box_z_range) != 2 or not all(math.isfinite(value) for value in self.box_z_range) or self.box_z_range[0] >= self.box_z_range[1]:
            raise ValueError("`box_z_range` must contain increasing finite bounds.")
        if self.box_encoding != 'ego_xyz_logwlh_sincos_v1' or self.detection_variant != 'deformable_xy_iterative_xyz_v1':
            raise ValueError("Unsupported detection representation or decoder variant.")

        if not math.isfinite(self.encoder_dropout) or not 0 <= self.encoder_dropout < 1:
            raise ValueError("`encoder_dropout` must be finite and in `[0, 1)`.")
        if self.position_variant != 'learned_row_column_sum':
            raise ValueError("Unsupported BEV position variant.")

        if self.attention_chunk_size is not None and (type(self.attention_chunk_size) is not int or self.attention_chunk_size < 1):
            raise ValueError("`attention_chunk_size` must be a positive integer or None.")
        if len(self.bev_shape) != 2 or any(type(size) is not int or size < 1 for size in self.bev_shape):
            raise ValueError("`bev_shape` must contain two positive integers.")
        if (
            len(self.bev_range) != 4
            or not all(math.isfinite(value) for value in self.bev_range)
            or self.bev_range[0] >= self.bev_range[2]
            or self.bev_range[1] >= self.bev_range[3]
        ):
            raise ValueError("`bev_range` must have increasing finite xy bounds.")
        if (
            len(self.reference_height_range) != 2
            or not all(math.isfinite(value) for value in self.reference_height_range)
            or self.reference_height_range[0] >= self.reference_height_range[1]
        ):
            raise ValueError("`reference_height_range` must have increasing finite bounds.")
        if type(self.detach_history) is not bool:
            raise ValueError("`detach_history` must be Boolean.")
        if self.sca_variant != 'cyclic_height_points_camera_mean' or self.tsa_variant != 'aligned_history_current_separate_softmax_mean':
            raise ValueError("Unsupported spatial or temporal attention variant.")

        if type(self.model_dim) is not int or self.model_dim < 1:
            raise ValueError("`model_dim` must be a positive integer.")
        if self.model_dim % self.num_decoder_heads:
            raise ValueError("`model_dim` must be divisible by `num_decoder_heads`.")
        if self.model_dim % self.num_attention_heads:
            raise ValueError("`model_dim` must be divisible by `num_attention_heads`.")
        if type(self.freeze_batch_norm) is not bool:
            raise ValueError("`freeze_batch_norm` must be Boolean.")
        if self.backbone not in ('resnet18', 'resnet50') or self.fpn_variant != 'c4_c5_topdown_p6_conv':
            raise ValueError("Unsupported backbone or FPN variant.")

        allowed_weights = (None, 'IMAGENET1K_V1', 'IMAGENET1K_V2') if self.backbone == 'resnet50' else (None, 'IMAGENET1K_V1')
        if self.backbone_weights not in allowed_weights or (self.backbone_weights is not None and self.backbone_checkpoint is not None):
            raise ValueError("Choose supported backbone weights or a local checkpoint, not both.")
        if not math.isfinite(self.query_init_std) or self.query_init_std <= 0:
            raise ValueError("`query_init_std` must be finite and positive.")
        if type(self.head_hidden_layers) is not int or self.head_hidden_layers < 1:
            raise ValueError("`head_hidden_layers` must be a positive integer.")

        if self.backbone_checkpoint is not None and not isinstance(self.backbone_checkpoint, str):
            raise ValueError("`backbone_checkpoint` must be a path string or None.")

    @property
    def detection_center_range(self) -> Tuple[float, ...]:
        return (*self.bev_range[:2], self.box_z_range[0], *self.bev_range[2:], self.box_z_range[1])

    def validate_data_config(self, data_config: DataConfig) -> None:
        """
        Reject mismatched detector and target box conventions before training.

        Parameters
        ----------
        data_config : DataConfig
            Target encoding and center normalization used by the DataLoader.
        """
        if data_config.box_encoding != self.box_encoding or data_config.center_range != self.detection_center_range:
            raise ValueError("Model and data box encoding/center bounds must match.")
