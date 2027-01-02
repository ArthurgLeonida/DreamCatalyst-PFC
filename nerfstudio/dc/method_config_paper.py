"""The configuration of the paper (revised manuscript), for every scene and edit.

The method of the paper: the source blend with the edit mask S, the outside anchor on
the source mask S_src, and skip guidance (STG) with its bump. To use it, copy this file
over method_config.py in the same folder, which scripts/edit.sh reads:

    cp nerfstudio/dc/method_config_paper.py nerfstudio/dc/method_config.py

The values equal REDUCED in scripts/revision_queue.py. Restore method_config.py before
you run that queue: its variants are overrides of the committed method_config.py, which
is the extended version with the voxel cache.

The other configurations of the paper change only these values of this file:

  DreamCatalyst (upstream: DDS + IP2P + FreeU + psi):
      source_blend_localization_enabled=False, outside_mask_anchor_weight=0.0, stg_scale=0.0
      (psi=0.15, 0.25 or 0.325 for the sweep of the preservation weight)

  DreamCatalyst + mask:
      outside_mask_anchor_weight=0.0, stg_scale=0.0

  Extended version (with the components that were tested and left out):
      eta_tag=1.2, cross_attention_mask_enabled=True, outside_mask_anchor_edit_release=True,
      latent_mean_anchor_weight=0.005, edit_strength_adaptation_enabled=True

  Extended version + voxel cache:
      the same, with mask_voxel_cache_enabled=True. The cache needs the cross-attention
      mask: without it the gate is zero and the cache adds nothing.

Symbols: S = target-instruction mask (M_tgt in the paper), S_src = source-instruction mask
(M_src), A = cross-attention mask (M_attn), s = edit strength in [0, 1].
"""

DC_CUSTOM_PARAMS = dict(
    # ---------------------------------------------------------------------
    # Guidance amplification (target branch only)
    # ---------------------------------------------------------------------
    eta_tag=1.0,                      # adaptive TAG ceiling; 1.0 = off
    stg_scale=3.0,                    # STG peak scale; 0.0 = off
    stg_skip_layers=[2],              # up-blocks whose self-attention STG skips
    stg_schedule_start_ratio=0.0,     # STG bump over training progress: zero
    stg_schedule_end_ratio=0.8,       # outside [start, end], peak at
    stg_bump_peak_ratio=0.5,          # start + ratio * (end - start)

    # ---------------------------------------------------------------------
    # Localization: where the edit may act (M = S; with A, M = max(S * A, min(S, S_src)))
    # ---------------------------------------------------------------------
    source_blend_localization_enabled=True,  # restrict the DDS delta to M
    gradient_mask_gamma=1.2,                 # S and S_src: sharpening exponent
    gradient_mask_blur=0.5,                  # S and S_src: Gaussian sigma (latent px)
    gradient_mask_raw_norm_quantile=0.95,    # voxel-cache input: S over this per-frame quantile
    gradient_mask_ema_memory_visits=5.0,     # S: per-view EMA memory, in visits of that view
    localization_source_timestep_ratio=0.5,  # S_src: noise level (fraction of training steps)
    localization_source_num_samples=4,       # S_src: noise draws averaged per view
    localization_source_seed=42,             # S_src: private RNG seed (training RNG untouched)

    cross_attention_mask_enabled=False,      # A: attention of the edit tokens (extended version)
    cross_attention_mask_layers=[1, 2],      # A: up-blocks read (16x16 and 32x32)
    cross_attention_mask_gamma=1.2,
    cross_attention_mask_blur=0.5,

    # ---------------------------------------------------------------------
    # Preservation: what stays like the source
    # ---------------------------------------------------------------------
    psi=0.075,                               # DreamCatalyst preservation weight (upstream)
    outside_mask_anchor_weight=0.25,         # extra weight outside P
    outside_mask_anchor_edit_release=False,  # False: P = S_src; True: P = max(S_src, M) (extended version)
    latent_mean_anchor_weight=0.0,           # per-channel latent-mean anchor (0.005 in the extended version)
    edit_strength_adaptation_enabled=False,  # True: STG scale and outside anchor times (1 - s) (extended version)
)


VOXEL_CACHE_PARAMS = dict(
    mask_voxel_cache_enabled=False,              # True only together with the extended version

    # Grid and backprojection
    mask_voxel_cache_resolution=64,              # voxels per axis
    mask_voxel_cache_accumulation_threshold=0.50,  # a ray must hit a surface to count
    mask_voxel_cache_bbox_observe_steps=50,      # steps observing points before building the grid
    mask_voxel_cache_bbox_observe_quantile=0.05, # per-view outlier clip of the observed box
    mask_voxel_cache_bbox_inflation=0.2,         # box margin for geometry the edit grows

    # Statistics
    mask_voxel_cache_ema_beta_camera_factor=0.5, # grid-mean decay 1 - 1 / (factor * N_cam)
    mask_voxel_cache_variance_decay=0.2,         # weight of the newest view in the cross-view variance

    # Confidence gates (each in [0, 1], multiplied)
    mask_voxel_cache_observation_fraction=0.10,  # count gate: ceil(fraction * N_cam) views,
    mask_voxel_cache_min_observations_floor=5,   #   clamped to [floor, cap]
    mask_voxel_cache_min_observations_cap=12,
    mask_voxel_cache_max_variance=0.02,          # variance gate: 1 - variance / max_variance (global)
    mask_voxel_cache_angular_freeze_warmup=50,   # angular gate: track the scene mean after this many
    mask_voxel_cache_angular_freeze_patience=100,  #   steps, freeze it 100 steps after its peak
    mask_voxel_cache_mass_threshold=0.18,        # mass gate: min(1, cached value / threshold)

    # Fusion: M += blend * confidence * G * max(cache - M, 0), positive only
    mask_voxel_cache_scale_normalize_quantile=0.95,  # stretch the cache read to [0, 1] first
    mask_voxel_cache_warmup_start=500,           # blend ramps 0 -> max_blend over
    mask_voxel_cache_warmup_end=1200,            #   [start, end] edit steps
    mask_voxel_cache_max_blend=0.2,
)
