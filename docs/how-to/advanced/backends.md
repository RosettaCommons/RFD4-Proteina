# Inference backends

The source checkout defaults to `inference_backend=auto`. On CUDA it checks whether
the installed BioIR runtime supports the model and its configuration. Otherwise it
uses native PyTorch. Search, guidance, trajectory export, external LoRA adapters
and `nn.*` overrides stay native in automatic mode.

- `inference_backend=native` selects PyTorch. The `compile_lengths` setting controls compilation.
- `inference_backend=bioir` requires a compatible runtime. Unsupported configurations
  and missing APIs raise an error before conversion.

The CUDA 13 extra installs BioIR. Version 0.3.0 changed its RFProteina API,
so this checkout selects native PyTorch with that version. BioIR 0.2.1 requires
Biotite 1.6 and cannot share an environment with TMol 1.2. The CUDA 12 profile
uses native PyTorch pending compatible BioIR wheels.

## BioIR compatibility

The following settings apply to runtimes that provide the full RFProteina API.
BioIR handles feature representations, sampling and the autoencoder. Input parsing,
structure formatting, metrics and reward adapters stay native.

Native beam search (`search.checkpoints`) runs through BioIR's own beam search, scored with the
native metric and oracle managers and the per-checkpoint `metrics` and `rewards` you configure. BioIR
supports one branching width, rollout scoring, a last checkpoint at the end of the schedule and a scalar
minimum for saved intermediates; `use_clean_prediction`, `continuation_criteria`, per-checkpoint
`n_branch`, `save_states` and `resume_from` are rejected. By default BioIR draws its own noise,
so results are not bitwise identical to the native backend; `bioir.match_reference_rng=true` draws in
native's order, which is what a one-to-one comparison needs. Under ODE sampling from identical noise, on
the released checkpoints in bf16 (144 PPI designs), the median aligned CA RMSD between the backends is
0.17 A after one step, 2.2 A after four and 0.8 A after sixty: bf16 kernel differences move trajectories
between basins after the first few steps and then neither grow nor heal. Compare designs by distribution,
not one to one. The first velocity prediction from identical noise is the exception, and `test_bioir_first_step_velocity_matches_native` pins it.

BioIR takes no padding buckets: `compile_lengths` is ignored, and each request runs at its own
length. CUDA graphs are captured per `(batch, tokens)` shape. The settings live under `bioir:` in
`configs/inference.yaml`:

| Key | Meaning | Default |
| --- | --- | --- |
| `bioir.cuda_graph` | Capture CUDA graphs for the velocity trunk | `true` |
| `bioir.cuda_graph_max_tokens` | Requests above this many tokens run the trunk eagerly (graph buffers grow with the square of the length); `null` keeps BioIR's limit | `511` |
| `bioir.max_graphs` | Graph slots; `null` reserves two (a full batch and its tail), an explicit value below two is rejected | `null` |
| `bioir.attention_backend` | BioIR attention kernel; `null` selects its default | `null` |
| `bioir.match_reference_rng` | Draw noise and feature permutations in the native backend's order, so one seed gives both backends the same noise; for accuracy comparison, costs an extra draw per design | `false` |

## What BioIR refuses rather than approximates

The bridge raises instead of silently running a different algorithm. It rejects:

- an installed BioIR that lacks what the workflow needs, checked before anything is converted: the model
  API (`graph_status`, `reset_graphs`, `configure_graphs`), the config fields `tail_steps`,
  `tail_step_multiplier`, decoder sequence-conditioning and `match_reference_rng`, and the random-stream
  hooks (`normal_draws`, `permutations`); and `RFProteinaVFStepConfig.tsr_scaled_score_drift`, which stochastic VF-TSR sampling uses;
- a checkpoint whose residue vocabulary or recycle conditioning the installed BioIR cannot convert,
  including runtimes without support for the released 147-class autoencoder or wide recycle conditioning;
- guidance, trajectory export, non-beam search and `search.continuation_policy` other than `stop`.

