import numpy as np
import taichi as ti
import torch
import math


@ti.data_oriented
class AdamOptimizer:

    def __init__(
        self,
        params_list: list,
        lr=0.001,
        betas=(0.9, 0.999),
        epsilon=1e-8,
    ):
        # Defined specifically.
        self.params_list = params_list
        self.shape_list = [p.shape for p in params_list]

        self.m = []
        self.v = []
        for shape in self.shape_list:
            self.m.append(ti.field(float, shape=shape))
            self.v.append(ti.field(float, shape=shape))

        #  Other hyperparameters
        self.lr = lr
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.epsilon = epsilon
        self.t = 0

    @ti.kernel
    def update_params(self, params: ti.template(), lr_t: ti.f32, m: ti.template(), v: ti.template()):
        for I in ti.grouped(params):
            # update momentum and variance
            m[I] = self.beta1 * m[I] + (1 - self.beta1) * params.grad[I]
            v[I] = self.beta2 * v[I] + (1 - self.beta2) * params.grad[I] ** 2

            m_hat = m[I] / (1 - self.beta1**self.t)
            v_hat = v[I] / (1 - self.beta2**self.t)

            params[I] -= lr_t * m_hat / (ti.sqrt(v_hat) + self.epsilon)

    def step(self):
        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)

        for id, params in enumerate(self.params_list):
            print(params.shape, self.m[id].shape, self.v[id].shape)
            self.update_params(params, lr_t, self.m[id], self.v[id])

        # Zero gradients after update
        self.zero_grad(self.params_list)

    def init(self):
        for i in range(len(self.shape_list)):
            self.m[i].fill(0)
            self.v[i].fill(0)

    def zero_grad(self, params_list: list):
        for params in params_list:
            params.grad.fill(0)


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


@ti.data_oriented
class TorchSGDOptimizer:
    def __init__(self, params_list, total_steps, lr=0.01, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False, warmup_steps=0):
        """
        params_list: [ti.field(...), ti.field(...), ...]
        lr: base learning rate
        momentum: SGD momentum
        dampening: momentum dampening
        weight_decay: L2 decay
        nesterov: use Nesterov momentum
        warmup_steps: linear warmup steps
        """
        self.params_list = params_list
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.global_step = 1
        self.base_lr = lr

        # Convert Taichi fields to Torch parameters
        self.torch_params = []
        for p in params_list:
            arr = p.to_numpy()
            t = torch.nn.Parameter(torch.tensor(arr, dtype=torch.float32))
            self.torch_params.append(t)

        # SGD optimizer
        self.optimizer = torch.optim.SGD(
            self.torch_params,
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

        # Learning rate scheduler (linear warmup)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self.lr_schedule,
        )

    def lr_schedule(self, step):
        # linear warmup
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps

        # cosine decay
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def step(self):
        """Perform one optimization step."""
        self._normal_step()
        self.global_step += 1

    def _normal_step(self):
        self.sync_param_from_taichi()
        self.sync_grad_from_taichi()

        self.optimizer.step()
        self.optimizer.zero_grad()

        self.sync_param_to_taichi()

        if self.scheduler is not None:
            self.scheduler.step()

    def sync_param_from_taichi(self):
        for torch_param, taichi_param in zip(self.torch_params, self.params_list):
            torch_param.data = torch.tensor(taichi_param.to_numpy(), dtype=torch.float32)

    def sync_grad_from_taichi(self):
        for torch_param, taichi_param in zip(self.torch_params, self.params_list):
            torch_param.grad = torch.tensor(taichi_param.grad.to_numpy(), dtype=torch.float32)

    def sync_param_to_taichi(self):
        for taichi_param, torch_param in zip(self.params_list, self.torch_params):
            taichi_param.from_numpy(torch_param.detach().cpu().numpy())
