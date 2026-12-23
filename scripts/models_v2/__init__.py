"""Stage V2-2 Physics-Guided Multimodal Flood Mapping Architecture Package (`scripts/models_v2/`)."""

from .dataset_v2 import (
    COV_V2_IDX,
    COV_V2_NAMES,
    DEFAULT_FASTCACHE_V2_DIR,
    DEFAULT_PROCESSED_V2_DIR,
    HYDRO_SCALAR_IDX,
    HYDRO_SCALAR_NAMES,
    Sen1Floods11V2Dataset,
    generate_realistic_cloud_mask,
    mirror_v2_to_fastcache,
)
from .hydro_flood_net_v2 import (
    V2_ABLATION_PRESETS,
    CloudGatedOpticalFusionDecoder,
    FPNDecoderV2,
    HydroFloodNetV2,
    OpticalEncoderV2,
    build_v2_model,
    load_a3_base_weights,
)
from .hydro_graph_v2 import (
    NEIGHBOR_SPECS,
    AnisotropicHydroGraphLayer,
    KalmanHydroGraphRefiner,
    MultiScaleHydroGraphBlock,
    compute_hydro_edge_potentials,
    compute_observation_uncertainty,
    gather_8_neighbors,
)
from .physics_gates_v2 import (
    MicrowavePhysicsGatingBlock,
    compute_canopy_double_bounce_prior,
    compute_specular_sand_susceptibility,
    prepare_optical_inputs,
    prepare_sar_terrain_inputs,
)
from .physics_loss_v2 import (
    PhysicsDistillFloodLoss,
    masked_bce_dice_loss,
    privileged_distillation_loss,
    soft_hydraulic_consistency_loss,
)

__all__ = [
    "COV_V2_IDX",
    "COV_V2_NAMES",
    "DEFAULT_FASTCACHE_V2_DIR",
    "DEFAULT_PROCESSED_V2_DIR",
    "HYDRO_SCALAR_IDX",
    "HYDRO_SCALAR_NAMES",
    "NEIGHBOR_SPECS",
    "V2_ABLATION_PRESETS",
    "AnisotropicHydroGraphLayer",
    "CloudGatedOpticalFusionDecoder",
    "FPNDecoderV2",
    "HydroFloodNetV2",
    "KalmanHydroGraphRefiner",
    "MicrowavePhysicsGatingBlock",
    "MultiScaleHydroGraphBlock",
    "OpticalEncoderV2",
    "PhysicsDistillFloodLoss",
    "Sen1Floods11V2Dataset",
    "build_v2_model",
    "compute_canopy_double_bounce_prior",
    "compute_hydro_edge_potentials",
    "compute_observation_uncertainty",
    "compute_specular_sand_susceptibility",
    "gather_8_neighbors",
    "generate_realistic_cloud_mask",
    "load_a3_base_weights",
    "masked_bce_dice_loss",
    "mirror_v2_to_fastcache",
    "prepare_optical_inputs",
    "prepare_sar_terrain_inputs",
    "privileged_distillation_loss",
    "soft_hydraulic_consistency_loss",
]
