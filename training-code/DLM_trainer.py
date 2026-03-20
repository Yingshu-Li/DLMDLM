import torch
import torch.nn as nn
from transformers import Trainer
from transformers.utils import logging

logger = logging.get_logger("dimple."+__name__)

class AutoRegressiveTrainer(Trainer):
    def __init__(self, loss_rescale, **kwargs):
        logger.debug("AutoRegressiveTrainer is initialized")
        self.loss_rescale = loss_rescale

        super().__init__(**kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            loss, _ = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        else:
            loss = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        loss = loss * self.loss_rescale
        
        return (loss, None) if return_outputs else loss

class DLMTrainer(Trainer):
    def __init__(self, dlm_args, **kwargs):
        self.sampling_eps = 1e-3
        self.mask_token_id = dlm_args.mask_token_id
        self.loss_fn = nn.CrossEntropyLoss(reduction='none') #CrossEntropyLoss(inplace_backward=True,reduction='none')

        self.dlm_args = dlm_args

        # NCF progress head
        if getattr(dlm_args, 'use_progress_head', False):
            self.progress_loss_fn = nn.SmoothL1Loss(reduction='none')
        else:
            self.progress_loss_fn = None

        super().__init__(**kwargs)

    def transition(self, inputs, sigma, mask_token_id):
        x_0 = inputs['input_ids']
        maskable_mask = inputs['mask_locations']
        core_mask = inputs.get('core_mask_locations', None)

        boost = self.dlm_args.core_findings_boost
        if core_mask is not None and boost != 1.0:
            move_chance = sigma.expand_as(x_0).clone()
            move_chance = torch.where(core_mask, torch.clamp(move_chance * boost, max=1.0), move_chance)
        else:
            move_chance = sigma

        move_indices = (torch.rand(*x_0.shape, device=x_0.device) < move_chance) & maskable_mask
        x_t = torch.where(move_indices, mask_token_id, x_0)

        inputs["input_ids"] = x_t
        return inputs, sigma

    def repeat_tensor_independent(self, tensor, repeats, dim=0):
        copies = [tensor.detach().clone() for _ in range(repeats)]
        return torch.cat(copies, dim=dim)

    def transition_dual(self, inputs, sigma, mask_token_id):

        x_0 = inputs['input_ids']
        maskable_mask = inputs['mask_locations']
        core_mask = inputs.get('core_mask_locations', None)

        boost = self.dlm_args.core_findings_boost
        if core_mask is not None and boost != 1.0:
            chance = sigma.expand_as(x_0).clone()
            chance = torch.where(core_mask, torch.clamp(chance * boost, max=1.0), chance)
            random_mask = torch.rand(*x_0.shape, device=x_0.device) < chance
        else:
            random_mask = torch.rand(*x_0.shape, device=x_0.device) < sigma

        move_indices_prime = (random_mask) & maskable_mask
        move_indices_dual = (~random_mask) & maskable_mask
        move_indices = torch.cat([move_indices_prime, move_indices_dual], dim=0)

        if inputs.get("pixel_values", None) is not None:
            inputs["pixel_values"] = self.repeat_tensor_independent(inputs["pixel_values"], repeats = 2, dim=0)
            inputs["image_grid_thw"] = self.repeat_tensor_independent(inputs["image_grid_thw"], repeats = 2, dim=0)
        inputs["input_ids"] = self.repeat_tensor_independent(inputs["input_ids"], repeats = 2, dim=0)
        inputs["attention_mask"] = self.repeat_tensor_independent(inputs["attention_mask"], repeats = 2, dim=0)
        inputs["labels"] = self.repeat_tensor_independent(inputs["labels"], repeats = 2, dim=0)
        inputs["mask_locations"] = self.repeat_tensor_independent(inputs["mask_locations"], repeats = 2, dim=0)
        if core_mask is not None:
            inputs["core_mask_locations"] = self.repeat_tensor_independent(inputs["core_mask_locations"], repeats = 2, dim=0)
        if inputs.get('progress_targets', None) is not None:
            inputs["progress_targets"] = self.repeat_tensor_independent(inputs["progress_targets"], repeats = 2, dim=0)
        inputs["position_ids"] = self.repeat_tensor_independent(inputs["position_ids"], repeats = 2, dim=1)
        inputs["rope_deltas"] = self.repeat_tensor_independent(inputs["rope_deltas"], repeats = 2, dim=0)

        inputs["input_ids"] = torch.where(move_indices, mask_token_id, inputs["input_ids"])

        return inputs, self.repeat_tensor_independent(sigma, repeats = 2, dim=0)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        
        input_ids = inputs['input_ids']
        t = (1 - self.sampling_eps) * torch.rand(input_ids.shape[0], device=input_ids.device) + self.sampling_eps

        if self.dlm_args.transition_mode == "linear":
            logger.warning_once(f"linear modification is triggered.")

            if self.dlm_args.mask_strategy == "single":
                sigma = t
                dsigma = 1

                inputs, sigma = self.transition(
                    inputs, 
                    sigma[:, None], 
                    mask_token_id=self.mask_token_id)
            elif self.dlm_args.mask_strategy == "dual":

                sigma = t
                dsigma = 1

                inputs, sigma = self.transition_dual(
                    inputs, 
                    sigma[:, None],
                    mask_token_id=self.mask_token_id
                    )
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError

        input_ids = inputs['input_ids']
        
        masked_ids = input_ids == self.mask_token_id # 1 for masked token, 0 for unmasked token
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=inputs['attention_mask'],
            position_ids=inputs['position_ids'],
            pixel_values=inputs.get('pixel_values',None),
            image_grid_thw=inputs.get('image_grid_thw',None),
            rope_deltas=inputs['rope_deltas'],
        )
        logits = outputs.logits
        progress_preds = getattr(outputs, 'progress_logits', None)

        logits = logits[:,:-1]

        labels = inputs['labels']
        labels = labels.masked_fill(~masked_ids, -100)
        labels = labels[:,1:]

        loss = self.loss_fn(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
        ).view(logits.shape[0], logits.shape[1])

        logger.warning_once(f"loss is calculated with dsigma, {type(dsigma)}, {dsigma}")
        loss = dsigma * loss

        loss = loss[labels != -100]  # remove padding
        loss = loss.mean()  # mean loss

        # --- NCF progress loss (before loss_rescale) ---
        if self.progress_loss_fn is not None and progress_preds is not None:
            progress_targets = inputs.get('progress_targets', None)
            if progress_targets is not None:
                valid_mask = (progress_targets >= 0)  # -1.0 = ignore

                if valid_mask.any():
                    valid_preds = progress_preds[valid_mask]
                    valid_targets = progress_targets[valid_mask]

                    p_loss_elements = self.progress_loss_fn(valid_preds, valid_targets)

                    # Position weighting: w_i = 1 + α*(1-r_i)
                    alpha = self.dlm_args.progress_position_alpha
                    position_weights = 1.0 + alpha * (1.0 - valid_targets)
                    p_loss_elements = p_loss_elements * position_weights

                    # Per-sample diffusion timestep weighting: w(t) = 1 - sigma
                    w_t_expanded = (1.0 - sigma).expand_as(progress_preds)
                    valid_w_t = w_t_expanded[valid_mask]
                    p_loss_elements = p_loss_elements * valid_w_t

                    p_loss = p_loss_elements.mean()

                    # Monotonic regularization: penalize r̂_{i+1} > r̂_i
                    mono_violations = torch.clamp(
                        progress_preds[:, 1:] - progress_preds[:, :-1], min=0)
                    mono_valid = valid_mask[:, 1:] & valid_mask[:, :-1]
                    if mono_valid.any():
                        mono_loss = mono_violations[mono_valid].mean()
                    else:
                        mono_loss = torch.tensor(0.0, device=loss.device)

                    loss = loss + self.dlm_args.progress_lambda * p_loss \
                                + self.dlm_args.progress_mono_lambda * mono_loss

                    # Log NCF metrics
                    if self.state.global_step % self.args.logging_steps == 0:
                        self.log({
                            "ncf/progress_loss": p_loss.detach().item(),
                            "ncf/mono_loss": mono_loss.detach().item(),
                            "ncf/progress_loss_weighted": (self.dlm_args.progress_lambda * p_loss).detach().item(),
                        })

        loss = loss * self.dlm_args.loss_rescale

        return (loss, None) if return_outputs else loss