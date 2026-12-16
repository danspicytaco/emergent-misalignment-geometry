"""Restore CUDA-paged moments after loading a CPU optimizer checkpoint."""


def paged_adamw_class():
    from bitsandbytes.optim import PagedAdamW8bit

    class ResumablePagedAdamW(PagedAdamW8bit):
        def load_state_dict(self, state_dict):
            # Trainer loads single-GPU optimizer checkpoints on CPU. A plain
            # bitsandbytes restore would turn paged moments into fixed CUDA tensors.
            super().load_state_dict(state_dict, move_to_device=False)
            for param, state in self.state.items():
                if param.device.type != "cuda" or param.numel() < 100_000:
                    continue
                for key in ("state1", "state2"):
                    saved = state[key]
                    buffer = self.get_state_buffer(param, dtype=saved.dtype)
                    buffer.copy_(saved)
                    state[key] = buffer

    return ResumablePagedAdamW
