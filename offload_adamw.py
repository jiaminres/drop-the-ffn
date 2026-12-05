"""CPU FP32 AdamW for a model with resident BF16 compute weights."""

import torch
from torch import nn


class CPUOffloadAdamW:
    def __init__(self, model, device, lr=3e-4):
        self.device = torch.device(device)
        self.model = model
        self._masters = {}
        canonical = {}
        aliases = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            first = canonical.setdefault(id(parameter), name)
            if name != first:
                aliases[name] = first
            elif parameter.requires_grad:
                if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
                    raise ValueError(f"{name} must start as a CPU FP32 parameter")
                self._masters[name] = nn.Parameter(parameter.detach().clone())

        model.to(device=self.device, dtype=torch.bfloat16)
        # Device conversion can replace Parameter objects. Restore ties explicitly.
        for alias, first in aliases.items():
            parent, _, attr = alias.rpartition(".")
            setattr(model.get_submodule(parent), attr, model.get_parameter(first))
        self._resident = {name: model.get_parameter(name) for name in self._masters}
        self._cuda = self.device.type == "cuda"
        buffer = torch.empty(sum(p.numel() for p in self._masters.values()),
                             dtype=torch.bfloat16, device="cpu", pin_memory=self._cuda)
        self._staging = {}
        offset = 0
        for name, master in self._masters.items():
            self._staging[name] = buffer.narrow(0, offset, master.numel()).view(master.shape)
            offset += master.numel()

        self._optimizer = torch.optim.AdamW([
            {"params": [p for p in self._masters.values() if p.ndim >= 2], "weight_decay": 0.1},
            {"params": [p for p in self._masters.values() if p.ndim < 2], "weight_decay": 0.0},
        ], lr=lr, betas=(0.9, 0.95), fused=True, foreach=False)

    @property
    def param_groups(self):
        return self._optimizer.param_groups

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)
        self._optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def collect_gradients(self):
        """Call after each microbatch backward, with its loss already scaled."""
        active = []
        for name, resident in self._resident.items():
            if resident.grad is not None:
                self._staging[name].copy_(resident.grad, non_blocking=self._cuda)
                resident.grad = None
                active.append(name)
        if self._cuda and active:
            torch.cuda.current_stream(self.device).synchronize()
        for name in active:
            master = self._masters[name]
            gradient = self._staging[name]
            if master.grad is None:
                master.grad = gradient.float()
            else:
                master.grad.add_(gradient)

    @torch.no_grad()
    def _upload(self, names):
        for name in names:
            staging = self._staging[name]
            staging.copy_(self._masters[name])
            self._resident[name].copy_(staging, non_blocking=self._cuda)
        if self._cuda:
            # The next D2H transfer reuses the same host memory.
            torch.cuda.current_stream(self.device).synchronize()

    def clip_and_step(self, max_norm):
        """Clip the accumulated FP32 gradients and return their pre-clip norm."""
        norm = nn.utils.clip_grad_norm_(self._masters.values(), max_norm, error_if_nonfinite=True)
        self._optimizer.step()
        self._upload(name for name, master in self._masters.items() if master.grad is not None)
        return norm

    def state_dict(self):
        state = self._optimizer.state_dict()
        state["fp32_master_weights"] = {name: p.detach() for name, p in self._masters.items()}
        return state

    @torch.no_grad()
    def load_state_dict(self, state):
        """Restore exact masters, or import AdamW state for an already-loaded FP32 model."""
        saved = state.get("fp32_master_weights")
        if saved is not None:
            if saved.keys() != self._masters.keys():
                raise ValueError("Offloaded FP32 master names differ from the model")
            for name, master in self._masters.items():
                weight = saved[name]
                if weight.shape != master.shape or weight.dtype != torch.float32:
                    raise ValueError(f"Invalid FP32 master shape or dtype for {name}")
        # A regular GPU AdamW checkpoint can provide the moments for a benchmark.
        # CPU AdamW must also keep its scalar step tensors on the host.
        groups = [dict(group, fused=True, capturable=False, foreach=False)
                  for group in state["param_groups"]]
        host_state = {
            key: {field: value.cpu() if torch.is_tensor(value) else value
                  for field, value in entry.items()}
            for key, entry in state["state"].items()
        }
        self._optimizer.load_state_dict({"state": host_state, "param_groups": groups})
        if saved is not None:
            for name, master in self._masters.items():
                master.copy_(saved[name])
            self._upload(self._masters)
