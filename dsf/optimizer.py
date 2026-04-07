import taichi as ti
import torch


@ti.data_oriented
class TorchAdamOptimizer:
    def __init__(self, params_list, lr=0.001, betas=(0.9, 0.999), eps=1e-8, warmup_steps=0, smoothing_K=0, sigma=0.1):
        """
        params_list: [ti.field(...), ti.field(...), ...]
        lr: base learning rate
        betas: Adam betas
        eps: Adam epsilon
        warmup_steps: linear warmup steps
        smoothing_K: Monte Carlo smoothing interval
        sigma: standard deviation for smoothing noise
        """
        self.params_list = params_list
        self.warmup_steps = warmup_steps
        self.global_step = 1
        self.base_lr = lr

        # Convert Taichi fields to Torch parameters
        self.torch_params = []
        for p in params_list:
            arr = p.to_numpy()
            t = torch.nn.Parameter(torch.tensor(arr, dtype=torch.float32))
            self.torch_params.append(t)

        # Adam optimizer
        self.optimizer = torch.optim.Adam(self.torch_params, lr=lr, betas=betas, eps=eps)

        # Learning rate scheduler (linear warmup)
        self.scheduler = None
        if warmup_steps > 0:
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps))

        # Randomized smoothing
        self.smoothing_K = smoothing_K
        self.sigma = sigma
        self.noise = [torch.zeros_like(p) for p in self.torch_params]

    def step(self):
        """Perform one optimization step."""
        if self.smoothing_K == 0:
            self._normal_step()
        else:
            self._smooth_step()
        self.global_step += 1

    def _normal_step(self):
        """Standard Adam step without smoothing."""
        self.sync_param_from_taichi()
        self.sync_grad_from_taichi()

        self.optimizer.step()
        self.optimizer.zero_grad()

        self.sync_param_to_taichi()

        if self.scheduler is not None:
            self.scheduler.step()

    def _smooth_step(self):
        """Monte Carlo smoothing step (add noise to parameters)."""
        if self.global_step % self.smoothing_K == 0:
            # On the K-th step, perform a normal Adam update
            self.sync_grad_from_taichi()
            for p in self.torch_params:  # average gradients over K steps
                p.grad /= self.smoothing_K

            self.optimizer.step()
            self.optimizer.zero_grad()

            self.sync_param_to_taichi()

            if self.scheduler is not None:
                self.scheduler.step()
        else:
            # On other steps, add noise to parameters
            if self.global_step % self.smoothing_K == 1:
                self.sync_param_from_taichi()

            self.sync_grad_from_taichi()
            for p, n in zip(self.torch_params, self.noise):
                local_sigma = self.sigma * torch.abs(p.data)
                local_sigma = torch.clamp(local_sigma, min=1e-6)
                n = torch.randn_like(p) * local_sigma
                p.data += n

            self.sync_param_to_taichi()

            # backtrace to the original parameters
            for p, n in zip(self.torch_params, self.noise):
                p.data -= n

    def sync_param_from_taichi(self):
        for torch_param, taichi_param in zip(self.torch_params, self.params_list):
            torch_param.data = torch.tensor(taichi_param.to_numpy(), dtype=torch.float32)

    def sync_grad_from_taichi(self):
        for torch_param, taichi_param in zip(self.torch_params, self.params_list):
            if torch_param.grad is None:
                torch_param.grad = torch.tensor(taichi_param.grad.to_numpy(), dtype=torch.float32)
            else:
                torch_param.grad += torch.tensor(taichi_param.grad.to_numpy(), dtype=torch.float32)

            # ? debug: Save torch grad and taichi grad increment to a txt file
            # torch_grad = torch_param.grad.detach().cpu().numpy()
            # taichi_grad = taichi_param.grad.to_numpy()
            # with open("temp/grad_log.txt", "a") as f:
            #     f.write("Torch grad:\n")
            #     np.savetxt(f, torch_grad)
            #     f.write("Taichi grad:\n")
            #     np.savetxt(f, taichi_grad)
            #     f.write("\n")

    def sync_param_to_taichi(self):
        for taichi_param, torch_param in zip(self.params_list, self.torch_params):
            taichi_param.from_numpy(torch_param.detach().cpu().numpy())