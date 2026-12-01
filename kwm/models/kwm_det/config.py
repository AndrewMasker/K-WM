from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KWMDetConfig:
    """Every DINO-WM model setting, with DINO-WM's Push-T values as defaults.

    Sources: conf/train.yaml (history, frameskip, embedding sizes, LRs),
    conf/predictor/vit.yaml (depth, heads, mlp_dim, dropout), train.py:243-265
    (n_patches, predictor width) and datasets/pusht_dset.py (proprio_dim).
    """

    # How to build it (read by the registry and KWMDet.from_config, not by the network)
    name: str = "kwm_det"               # the package kwm/registry.py imports (kwm/models/kwm_det/)
    load_encoder: bool = True           # False: no DINOv2, so only cached tokens are accepted

    # General
    n_K: int = 32                       # number of knowledge tokens in K
    d_K: int = 256                      # width of each knowledge token (divisible by n_heads_perception and n_heads_predictor)
    K_norm: str = "rmsnorm"             # idempotent norm on updated K: layernorm | rmsnorm | sphericalnorm

    # Observations and actions. configs/model/dino_wm.yaml links these to the data config.
    n_patches: int = 196                # 14 x 14: see encoder.py for why not 256
    visual_dim: int = 384               # DINOv2 ViT-S/14 width
    action_dim: int = 2                 # one env action (pusher delta)
    frameskip: int = 5                  # env actions per model step
    proprio_dim: int = 4                # agent position and velocity
    img_size: int = 224                 # frames arrive at this size; DINOv2 then sees 196 px
    encoder: str = "dinov2_vits14"      # torch.hub name of the frozen encoder

    # Perception readout and its embeddings (perception.py, embeddings.py)
    d_obs: int = 384                    # width of the shared observation tokens the readout attends over
    n_glob: int = 8                     # global query tokens, independent of the knowledge tokens
    n_heads_perception: int = 8         # attention heads in the readout; must divide d_K
    d_pos: int = 64                     # width of the visual sin-cos position code; must be divisible by 4
    n_proprio: int = 4                  # tokens the agent state is split into for the readout

    # Predictor and its embeddings
    n_A: int = 2                        # number of action tokens to project to
    depth_predictor: int = 6            # depth of the predictor
    n_heads_predictor: int = 8          # number of heads for the predictor
    hidden_ratio_predictor: float = 4.0 # hidden ratio for the predictor MLPs
    dropout_predictor: float = 0.0      # dropout for the predictor during training

    # Corrector
    depth_corrector: int = 6            # depth of the corrector's transformer
    n_heads_corrector: int = 8          # number of heads for the corrector's attention blocks
    hidden_ratio_corrector: float = 4.0 # hidden ratio for the corrector's MLPs
    dropout_corrector: float = 0.0      # dropout for the corrector during training

    # Optimizers (conf/train.yaml training.*): AdamW for the predictor, and one
    # for the action and proprio encoders together. Batch size and epochs are
    # train settings (configs/experiment/dino_wm_pusht.yaml).
    predictor_lr: float = 5e-4
    action_encoder_lr: float = 5e-4

    @property
    def model_action_dim(self) -> int:
        """Width of one model-step action: frameskip actions concatenated (10)."""
        return self.action_dim * self.frameskip

    @property
    def token_dim(self) -> int:
        """Width of one predictor token: visual + proprio emb + action emb = 384 + 10 + 10 = 404."""
        return self.visual_dim + self.proprio_emb_dim + self.action_emb_dim
