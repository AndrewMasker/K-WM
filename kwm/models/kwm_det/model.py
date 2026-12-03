from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import KWMDetConfig
from .encoder import DinoV2Encoder
from .predictor import Predictor
from .corrector import Corrector
from .decoder import Decoder

@dataclass
class KWMDetBelief:
    """K-WM-Det's "Belief": the latest frames of 404-dim patch tokens.

    K: (b, n_tokens, token_dim).

    ``extras`` is unused by KWMDet; it is a place for a caller to hang extra
    per-belief data without changing the class.
    """

    K: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

class KWMDet(nn.Module):
    """KWM-Det: frozen DINOv2 + k-state predictor/corrector + perception encoder + observation readout.

    Step-by-step interface (the method overview's predict/correct loop; used by the tests):
        init_belief(obs)          encode the first observation(s)
        predict(belief, action)   imagine one model step (5 env steps)
        correct(belief, obs)      overwrite the prediction with a real observation
        decode(belief)            features of the last frame, for the planning cost
        loss(batch)               teacher-forced latent MSE

    Observations are dicts::

        {"visual": images (b, 3, 224, 224) in [-1, 1]      # see kwm.data.pusht.preprocess_frames
                   or cached tokens (b, t, n_patches, visual_dim),
         "proprio": (b, proprio_dim), normalized}

    Actions are (b, t, frameskip * action_dim), normalized per env step and
    then concatenated.

    Args:
        cfg: architecture settings; DINO-WM's Push-T values if omitted.
        encoder: a ready-made frozen encoder (tests pass a tiny stand-in).
        load_encoder: if False and no encoder is given, build without one.
            The model then accepts cached tokens only, and nothing is downloaded.
        attention: predictor attention backend (``"explicit" | "sdpa" | "flex"``);
            ``kwm/perf.py:apply_perf`` can switch this after construction.

    Submodules (their names match the released checkpoint's keys):
        encoder          frozen DINOv2 (or None)
        action_encoder   10 -> 10 per step
        proprio_encoder  4 -> 10 per step
        predictor        the ViT in predictor.py
    """

    def __init__(self, cfg: KWMDetConfig | None = None, encoder: nn.Module | None = None,
                 load_encoder: bool | None = None, attention: str = "sdpa", kv_cache: bool = True):
        """Build the four submodules from ``cfg`` (see the class docstring for the arguments)."""
        super().__init__()
        # `cfg or KWMDetConfig()`: use the defaults when no config is given. Stored
        # on self so every method can read the sizes.
        self.cfg = cfg = cfg or KWMDetConfig()
        self._fused_optimizer = False                                         # toggled by configure_perf()
        self._kv_cache = kv_cache                                             # prefix KV cache + last-layer trim in rollout()
        # The encoder is optional: with cached tokens it is never needed, and
        # loading it pulls DINOv2 from torch.hub.
        if load_encoder is None:                                              # not given: the config decides
            load_encoder = cfg.load_encoder
        if encoder is None and load_encoder:
            encoder = DinoV2Encoder(name=cfg.encoder, img_size=cfg.img_size)  # downloads DINOv2 on first use
        self.encoder = encoder                                                # may be None: then only cached tokens are accepted
        # Predictor P: rolls K forward one step from a chunked action vector.
        self.predictor = Predictor(
            d_K          = cfg.d_K ,
            n_A          = cfg.predictor.n_A ,
            d_a          = cfg.model_action_dim ,  # action_dim * frameskip: one model-step action chunk
            depth        = cfg.predictor.depth ,
            n_heads      = cfg.predictor.n_heads ,
            norm         = cfg.K_norm ,
            hidden_ratio = cfg.predictor.hidden_ratio ,
            dropout      = cfg.predictor.dropout ,
        )
        # Corrector C: reads the observation and adds a residual correction to P's prediction K_hat.
        self.corrector = Corrector(
            d_obs              = cfg.perception.d_obs ,
            n_glob             = cfg.perception.n_glob ,
            d_K                = cfg.d_K ,
            n_heads_perception = cfg.perception.n_heads ,
            n_patches          = cfg.n_patches ,
            d_pos              = cfg.perception.d_pos ,
            d_viz              = cfg.visual_dim ,
            n_proprio          = cfg.perception.n_proprio ,
            d_proprio          = cfg.proprio_dim ,
            depth              = cfg.corrector.depth ,
            n_heads_corrector  = cfg.corrector.n_heads ,
            norm               = cfg.K_norm ,
            hidden_ratio       = cfg.corrector.hidden_ratio ,
            dropout            = cfg.corrector.dropout ,
        )
        # Decoder D: reconstructs visual patch tokens and agent state from K.
        self.decoder = Decoder(
            d_dec        = cfg.decoder.d_dec ,
            depth        = cfg.decoder.depth ,
            n_heads      = cfg.decoder.n_heads ,
            d_K          = cfg.d_K ,
            n_patches    = cfg.n_patches ,
            d_pos        = cfg.decoder.d_pos ,
            d_viz        = cfg.visual_dim ,
            d_proprio    = cfg.proprio_dim ,
            hidden_ratio = cfg.decoder.hidden_ratio ,
            dropout      = cfg.decoder.dropout ,
        )

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved runtime perf settings (fused AdamW and transformer compile)."""
        self._fused_optimizer = bool(perf.fused_optimizer)
        self._kv_cache = bool(getattr(perf, "kv_cache", True))
        if perf.compile:
            # Compile only the hot transformer stacks in-place so state_dict keys stay clean
            # (and perception_readout stays uncompiled so toggling return_attn avoids recompiles).
            self.predictor.transformer.compile(mode=perf.compile_mode)
            self.corrector.transformer.compile(mode=perf.compile_mode)
            self.decoder.transformer.compile(mode=perf.compile_mode)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kwargs) -> "KWMDet":
        """Build from the resolved ``model`` config (KWMDetConfig's fields).

        This is what ``build`` (below) calls for the registry. ``cfg`` is a
        plain dict. It is checked against ``KWMDetConfig``, so a key the model
        does not have or a value of the wrong type is an error here, not
        silently ignored. ``kwargs`` go to ``__init__`` (e.g. a ready-made ``encoder``).
        """
        # Merge onto the dataclass schema: unknown keys raise ConfigKeyError, bad types ValidationError.
        config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(KWMDetConfig), dict(cfg)))
        return cls(config, **kwargs)                     # cls is KWMDet (or a subclass)

    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """obs -> {"visual": (b, t, n_patches, visual_dim), "proprio": (b, t, model_action_dim)}.

        ``obs["visual"]`` may be images (5 dims: b, t, 3, H, W), which go
        through the frozen encoder, or already-encoded tokens (4 dims:
        b, t, P, 384), which are used as they are. Either way the result has
        exactly ``n_patches`` tokens per frame, or this raises.
        """
        visual = obs["visual"]        # images or tokens; the number of dims tells them apart
        if visual.dim() == 5:         # raw images: run the frozen encoder
            if self.encoder is None:  # built with load_encoder=False
                raise ValueError("got images but the model has no encoder (load_encoder=false); "
                                 "pass cached tokens or re-run with model.load_encoder=true")
            b, t = visual.shape[:2]   # batch size and number of frames
            # The encoder takes a flat batch of images: (b, t, 3, H, W) -> (b * t, 3, H, W),
            # returns (b * t, P, 384), and we fold time back out: -> (b, t, P, 384).
            visual = self.encoder(visual.flatten(0, 1)).reshape(b, t, -1, self.cfg.visual_dim)
        # e.g. 256-patch tokens made at 224 px would not fit the positional table
        if visual.shape[2] != self.cfg.n_patches:
            raise ValueError(f"expected {self.cfg.n_patches} patches per frame, got {visual.shape[2]}")
        # Proprio (b, t, 4) -> (b, t, 10). This embedding is *trained*, unlike the visual part.
        return {"visual": visual, "proprio": obs["proprio"]}

    def _encode_single_obs(self , obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """obs -> {"visual": (b, 1, n_patches, visual_dim), "proprio": (b, 1, model_action_dim)}.

        ``obs["visual"]`` may be images (5 dims: b, 1, 3, H, W), which go
        through the frozen encoder, or already-encoded tokens (4 dims:
        b, 1, P, 384), which are used as they are.
        """
        if (obs["visual"].shape[1] != 1) or (obs["proprio"].shape[1] != 1):
            raise ValueError(f"_encode_single_obs must be given obs with time dimension 1; got visual: {obs['visual'].shape[1]} and proprio: {obs['proprio'].shape[1]}")
        obs = self.encode_obs(obs)
        return {k: torch.squeeze(v , dim=1) for k , v in obs.items()}

    # ---------------------------------------------- belief-planning adapter
    # Invented for K-WM. These four methods make a step-by-step predict/correct 
    # filter for K-WM's belief planner and rollout diagnostics.
    def init_belief(self , obs: Mapping[str, torch.Tensor]) -> KWMDetBelief:
        obs = self._encode_single_obs(obs)
        B = obs["visual"].shape[0]
        K = torch.randn(B , self.cfg.n_K , self.cfg.d_K , device=obs["visual"].device)
        for _ in range(self.cfg.init_belief_steps):
            K , _ , _ = self.corrector(K=K , obs=obs)
        return KWMDetBelief(K=K)

    def predict(self , belief: KWMDetBelief , action: torch.Tensor) -> KWMDetBelief:
        K_hat = self.predictor(K=belief.K , a=action)
        return KWMDetBelief(K=K_hat)

    def correct(self , belief: KWMDetBelief , obs: Mapping[str, torch.Tensor]) -> KWMDetBelief:
        obs = self._encode_single_obs(obs)
        K , _ , _ = self.corrector(K=belief.K , obs=obs)
        return KWMDetBelief(K=K)

    def decode(self , belief: KWMDetBelief) -> dict[str, torch.Tensor]:
        return self.decoder(K=belief.K)

    # ---------------------------------------------------- framework contract
    # Duck-typed training and checkpointing hooks called by kwm/train.py and
    # kwm/runs.py (alongside from_config, configure_perf, and module-level build).
    def loss(self , batch: Mapping[str, Any]) -> tuple[torch.Tensor , dict[str, Any]]:
        """The loss for kwm-det.

        batch: {"obs": {"visual", "proprio"} with T frames,
                "action": (b, T, frameskip * action_dim)
        T is the number of model steps in a rollout. It is padded to the longest in the batch/dataset

        Returns (loss, components) with DINO-WM's names: z_loss, z_visual_loss and z_proprio_loss.
        """
        B = batch["obs"]["visual"].shape[0]
        T = batch["obs"]["visual"].shape[1]

        obs = batch["obs"]
        action = batch["action"]

    # Stage 1: Closed-loop filtering pass (predict -> correct)
        K = self.init_belief(self.extract_obs(obs=obs , at=slice(0,1))).K # The slice is to keep the time dim alive

        obs = self.encode_obs(obs) # (B , T , n_patches , visual_dim) and (B , T , model_action_dim)

        Ks = [K] # Will be a T long list of (B , n_K , d_K) Tensors
        K_hats = [] # Will be a T - 1 long list of (B , n_K , d_K) Tensors
        z_obs = []
        delta_Ks = []

        for i in range(T - 1):
            K_hat = self.predictor(K=K , a=action[: , i])
            K , delta_K , z = self.corrector(K=K_hat , obs=self.extract_obs(obs=obs , at=i+1))
            Ks.append(K)
            K_hats.append(K_hat)
            z_obs.append(z["z_obs"])
            delta_Ks.append(delta_K)

        Ks = torch.stack(Ks , dim=1) # (B , T , n_K , d_K)
        K_hats = torch.stack(K_hats , dim=1) # (B , T - 1 , n_K , d_K)
        z_obs = torch.stack(z_obs , dim=1) # (B , T - 1 , n_K , d_K)

        """L_rec_viz and L_rec_proprio"""
        pred , visual_obs_rec = self.get_pred_and_visual_obs_rec(Ks=Ks, obs=obs)

        # Calculate loss
        L_rec_viz = F.mse_loss(pred["visual"] , visual_obs_rec)
        L_rec_proprio = F.mse_loss(pred["proprio"] , obs["proprio"])

        """L_dyn and L_rep"""
        d_dyn = self.token_dist(K_hats , Ks[: , 1:].detach())
        d_rep = self.token_dist(K_hats.detach() , Ks[: , 1:])
        L_dyn = d_dyn.clamp(min=self.cfg.loss.tau).mean()
        L_rep = d_rep.clamp(min=self.cfg.loss.tau).mean()

        """L_var"""
        L_var = self.var_floor(Ks) + self.var_floor(z_obs)

        # Stage 2: Open-loop 
        rollout_steps = self.cfg.loss.rollout_steps
        s = self.cfg.loss.rollout_stride
        starting_index = torch.arange(start=0 , end=T-rollout_steps , step=s , device=Ks.device) # (ceil(T-rollout_steps/s),) or (n_chunks,)
        n_chunks = starting_index.shape[0]
        steps = torch.arange(start=1 , end=rollout_steps+1 , device=Ks.device) # (h,)
        target_indices = starting_index[: , None] + steps[None , :] # (n_chunks , rollout_steps)

        K_start = Ks[: , starting_index].detach() # (B , n_chunks , n_K , d_K)
        K_real = Ks[: , target_indices].detach() # (B , n_chunks , rollout_steps , n_K , d_K)
        a_roll = action[: , target_indices - 1] # (B , n_chunks , rollout_steps , model_action_dim)

        K_roll = self.open_loop_rollout(K=K_start.reshape(B*n_chunks , self.cfg.n_K , -1) , # (B*n_chunks , n_K , d_K)
                                        action=a_roll.reshape(B*n_chunks , rollout_steps , -1)) # (B*n_chunks , roullout_steps , model_action_dim)
        K_roll = torch.stack(K_roll , dim=1) # (B*n_chunks , rollout_steps , n_K , d_K)
        K_roll = K_roll.reshape(B , n_chunks , rollout_steps, self.cfg.n_K , -1) # (B , n_chunks , rollout_steps , n_K , d_K)

        """L_roll_match"""
        d_roll = self.token_dist(K_roll , K_real)
        L_roll_match = d_roll.clamp(min=self.cfg.loss.tau).mean()

        """L_roll_rec_viz and L_roll_rec_proprio"""
        viz_real = obs["visual"][: , target_indices] # (B , n_chunks , rollout_steps , n_patches , visual_dim)
        proprio_real = obs["proprio"][: , target_indices] # (B , n_chunks , rollout_steps , proprio_dim)

        viz_real = viz_real.reshape(B*n_chunks , rollout_steps , self.cfg.n_patches , self.cfg.visual_dim) # (B*n_chunks , rollout_steps , n_patches , visual_dim)
        proprio_real = proprio_real.reshape(B*n_chunks , rollout_steps , self.cfg.proprio_dim) # (B*n_chunks , rollout_steps , proprio_dim)
        K_roll = K_roll.reshape(B*n_chunks , rollout_steps , self.cfg.n_K , self.cfg.d_K) # (B*n_chunks , rollout_steps , n_K , d_K)
        obs_real = {"visual": viz_real , "proprio": proprio_real}
        pred , visual_obs_rec = self.get_pred_and_visual_obs_rec(K_roll , obs_real)
        pred = {
            "visual": pred["visual"].reshape(B , n_chunks , rollout_steps , self.cfg.loss.n_rec_patches , self.cfg.visual_dim) , # (B , n_chunks , rollout_steps , n_rec_patches , visual_dim)
            "proprio": pred["proprio"].reshape(B , n_chunks , rollout_steps , self.cfg.proprio_dim) # (B , n_chunks , rollout_steps , proprio_dim)
        }
        visual_obs_rec = visual_obs_rec.reshape(B , n_chunks , rollout_steps , self.cfg.loss.n_rec_patches , self.cfg.visual_dim) # (B , n_chunks , rollout_steps , n_rec_patches , visual_dim)
        proprio_real = proprio_real.reshape(B , n_chunks , rollout_steps , self.cfg.proprio_dim)

        L_roll_rec_viz = F.mse_loss(pred["visual"] , visual_obs_rec)
        L_roll_rec_proprio = F.mse_loss(pred["proprio"] , proprio_real)

        """Final Bit"""
        L = (
            self.cfg.loss.l_rec_viz          * L_rec_viz          + 
            self.cfg.loss.l_rec_proprio      * L_rec_proprio      + 
            self.cfg.loss.l_dyn              * L_dyn              + 
            self.cfg.loss.l_rep              * L_rep              + 
            self.cfg.loss.l_var              * L_var              + 
            self.cfg.loss.l_roll_match       * L_roll_match       + 
            self.cfg.loss.l_roll_rec_viz     * L_roll_rec_viz     + 
            self.cfg.loss.l_roll_rec_proprio * L_roll_rec_proprio
        )

        components = {
            "L_rec_viz"          : L_rec_viz ,         
            "L_rec_proprio"      : L_rec_proprio ,     
            "L_dyn"              : L_dyn ,             
            "L_rep"              : L_rep ,             
            "L_var"              : L_var ,             
            "L_roll_match"       : L_roll_match ,      
            "L_roll_rec_viz"     : L_roll_rec_viz ,    
            "L_roll_rec_proprio" : L_roll_rec_proprio ,
            "d_dyn"              : d_dyn.mean() ,
            "d_rep"              : d_rep.mean() , 
            "delta_K_norm"       : torch.stack(delta_Ks , dim=1).norm(dim=-1).mean()
        }

        return L , components

    def extract_obs(self , obs: Mapping[str, torch.Tensor] , at: int | slice) -> Mapping[str, torch.Tensor]:
        return {k: v[: , at] for k, v in obs.items()}
    def token_dist(self , a , b):
        return (a - b).pow(2).mean(dim=(-2 , -1))
    def var_floor(self , x):
        return F.relu(self.cfg.loss.gamma_var - (x.var(dim=0) + 1e-4).sqrt()).mean()

    def open_loop_rollout(self , K: torch.Tensor , action: torch.Tensor) -> torch.Tensor:
        T = action.shape[1]
        K_hats = []
        for i in range(T):
            K = self.predictor(K=K , a=action[: , i , :])
            K_hats.append(K)
        return K_hats

    def get_pred_and_visual_obs_rec(self , Ks , obs):
        B = Ks.shape[0]
        T = Ks.shape[1]
        # Reshape Ks to have time in batch axis: (B*T , n_K , d_K)
        Ks_flat = Ks.reshape(B*T , self.cfg.n_K , -1)

        # Generate random patch indices: (B*T , n_rec_patches)
        patch_idx = torch.rand(B*T , self.cfg.n_patches , device=Ks.device).argsort(dim=1)[: , :self.cfg.loss.n_rec_patches] 

        # Get predictions of decoded observations: (B*T , n_rec_patches , visual_dim) and (B*T , proprio_dim)
        pred = self.decoder(K=Ks_flat , patch_idx=patch_idx)

        # Reshape pred back to time having its own axis
        pred = {"visual": pred["visual"].reshape(B , T , self.cfg.loss.n_rec_patches , -1) , # (B , T , n_rec_patches , visual_dim)
                "proprio": pred["proprio"].reshape(B , T , -1)}     # (B , T , proprio_dim)

        # Reshape patch_idx so it has a proper time axis and matches the shape of obs["visual"]
        patch_idx = patch_idx.reshape(B , T , -1)                                               # (B , T , n_rec_patches)
        patch_idx = torch.unsqueeze(patch_idx , 3)                                              # (B , T , n_rec_patches , 1)
        patch_idx = patch_idx.expand(B , T , self.cfg.loss.n_rec_patches , self.cfg.visual_dim) # (B , T , n_rec_patches , visual_dim)

        # Gather the actual observations at the correct patch ids
        visual_obs_rec = torch.gather(obs["visual"] , 2 , patch_idx) # (B , T , n_rec_patches , visual_dim)
        visual_obs_rec = self.visual_target(visual_obs_rec) # Do the layernorm on the targets if required

        return pred , visual_obs_rec

    def visual_target(self , visual: torch.Tensor) -> torch.Tensor:
        """Frozen encoder tokens -> the space the decoder outputs live in"""
        if self.cfg.decoder.viz_target_layernorm:
            visual = F.layer_norm(visual , visual.shape[-1:])
        return visual

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen encoder, which is reloaded from torch.hub.

        kwm/runs.py saves this instead of the full state dict, so run
        checkpoints do not carry a copy of DINOv2's roughly 21M frozen parameters.
        """
        # state_dict() keys look like "predictor.transformer.layers.0.0.to_qkv.weight";
        # everything under "encoder." is DINOv2.
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def train_window(self):
        return self.cfg.loss.window_len , self.cfg.frameskip

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """KWMDet's optimizer.
        """
        return [
            torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr=self.cfg.lr, fused=self._fused_optimizer),
        ]

def build(cfg: dict) -> "KWMDet":
    """``model=kwm_det`` -> KWMDet: what kwm/registry.py calls for this package (exported in ``__init__.py``)."""
    return KWMDet.from_config(cfg)
