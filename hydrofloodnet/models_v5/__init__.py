"""V5 Physics-Guided Multimodal Flood Mapping Model Package (`scripts/v5/models_v5/`)."""

from .dataset_v5 import (
    V5_CAUSAL90D_10CH_NAMES,
    V5_SAR_10CH_NAMES,
    Sen1Floods11V5Dataset,
    WeakPretrainV5Dataset,
    build_v5_causal90d_10ch_np,
    build_v5_sar_10ch_np,
    prepare_v5_optical_inputs,
    unpack_v5_handlabeled_fastcache,
    unpack_v5_weak_fastcache,
)
from .hydro_flood_net_v5 import (
    ConflictSelectiveAsyncGateV5,
    CrossLevelFFTBoundaryBlockV5,
    EdgeAdherentHydroDAGBlockV5,
    FairInputSMPBaselineV5,
    HydroFloodNetV5,
    V5_MODEL_SPECS,
    build_v5_model,
    verify_v5_model_invariants,
)
from .losses_v5 import (
    V5PhysicsDistillLoss,
    V5WeakSymmetricLoss,
    masked_bce_dice_loss,
)

__all__ = [
    "V5_SAR_10CH_NAMES",
    "V5_CAUSAL90D_10CH_NAMES",
    "V5_MODEL_SPECS",
    "Sen1Floods11V5Dataset",
    "WeakPretrainV5Dataset",
    "build_v5_sar_10ch_np",
    "build_v5_causal90d_10ch_np",
    "prepare_v5_optical_inputs",
    "unpack_v5_handlabeled_fastcache",
    "unpack_v5_weak_fastcache",
    "EdgeAdherentHydroDAGBlockV5",
    "CrossLevelFFTBoundaryBlockV5",
    "ConflictSelectiveAsyncGateV5",
    "HydroFloodNetV5",
    "FairInputSMPBaselineV5",
    "build_v5_model",
    "verify_v5_model_invariants",
    "V5PhysicsDistillLoss",
    "V5WeakSymmetricLoss",
    "masked_bce_dice_loss",
]
