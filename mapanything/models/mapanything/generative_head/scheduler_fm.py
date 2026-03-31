import torch


class FlowMatchingEulerScheduler:
    def __init__(
        self,
        num_inference_steps: int,
        scheduler_type: str = "flow_matching",
        num_train_timesteps: int = 1000,
        prediction_type: str = "velocity",
        sigma_min: float = 1e-4,
    ):
        self.num_inference_steps = num_inference_steps
        self.scheduler_type = scheduler_type
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        self.sigma_min = sigma_min

    def get_timesteps(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.linspace(
            0.0,
            1.0,
            steps=self.num_inference_steps + 1,
            device=device,
            dtype=dtype,
        )

    def step(
        self,
        sample: torch.Tensor,
        vector_field: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        return sample + delta_t * vector_field
