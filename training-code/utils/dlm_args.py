
from typing import Any, Optional, Union
from dataclasses import asdict, dataclass, field, fields


@dataclass
class DLMTrainingArguments:
    mask_token_id: int = field(
        default=None,
        metadata={
            "help": "ID for the special mask token"
        },
    )
    transition_mode: Optional[str] = field(
        default='linear',
        metadata={
            "help": "Transition mode for the mask token, support only linear now"
        },
    )
    seq_length: Optional[int] = field(
        default=None,
        metadata={
            "help": "Sequence length for the model"
        },
    )
    loss_rescale: Optional[float] = field(
        default=1.0,
        metadata={
            "help": "Rescale the loss for the model"
        },
    )
    mask_strategy: Optional[str] = field(
        default="single",
        metadata={
            "help": "Mask strategy for the model, support only single and dual now"
        },
    )
    shift: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Whether the MLLM shift the labels"
        },
    )
    core_findings_boost: Optional[float] = field(
        default=1.0,
        metadata={
            "help": "Multiplicative boost for core findings mask probability (1.0 = no boost)"
        },
    )
    use_progress_head: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Enable the Normalized Completion Field (NCF) auxiliary head"
        },
    )
    progress_lambda: Optional[float] = field(
        default=0.1,
        metadata={
            "help": "Weight for progress loss (λ_p)"
        },
    )
    progress_mono_lambda: Optional[float] = field(
        default=0.01,
        metadata={
            "help": "Weight for monotonic regularization (λ_m)"
        },
    )
    progress_position_alpha: Optional[float] = field(
        default=1.0,
        metadata={
            "help": "Position weighting: w_i = 1 + alpha*(1-r_i). 0 disables."
        },
    )
    progress_stop_alpha: Optional[float] = field(
        default=0.5,
        metadata={
            "help": "Weight of P(EOS) in combined stop score (inference)"
        },
    )
    progress_stop_beta: Optional[float] = field(
        default=0.5,
        metadata={
            "help": "Weight of (1-progress) in combined stop score (inference)"
        },
    )
    progress_stop_tau: Optional[float] = field(
        default=0.4,
        metadata={
            "help": "Threshold for combined stop score (inference)"
        },
    )
    progress_stop_k: Optional[int] = field(
        default=2,
        metadata={
            "help": "Consecutive window size for stop confirmation (inference)"
        },
    )
