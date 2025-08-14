import numpy as np
import taichi as ti
import torch


@ti.data_oriented
class AdamOptimizer:
    def __init__(
        self,
        shape_list,
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        # Defined specifically.
        self.shape_list = shape_list

        self.m = []
        self.v = []
        for shape in shape_list:
            self.m.append(ti.field(float, shape=shape))
            self.v.append(ti.field(float, shape=shape))

        #  Other hyperparameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

    @ti.kernel
    def update_params(self, params: ti.template(), lr_t: ti.f32, id: ti.template()):
        for I in ti.grouped(params):
            # update momentum and variance
            self.m[id][I] = self.beta1 * self.m[id][I] + (1 - self.beta1) * params.grad[I]
            self.v[id][I] = self.beta2 * self.v[id][I] + (1 - self.beta2) * params.grad[I] ** 2

            m_hat = self.m[id][I] / (1 - self.beta1**self.t)
            v_hat = self.v[id][I] / (1 - self.beta2**self.t)

            params[I] -= lr_t * m_hat / (ti.sqrt(v_hat) + self.epsilon)

    def step(
        self,
        params_list: list,
    ):
        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)

        for id, params in enumerate(params_list):
            self.update_params(params, lr_t, id)

    def init(self):
        for i in range(len(self.shape_list)):
            self.m[i].fill(0)
            self.v[i].fill(0)

    def zero_grad(self, params_list: list):
        for params in params_list:
            params.grad.fill(0)


@ti.data_oriented
class TorchAdamOptimizer:
    def __init__(self, params_list, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        """
        params_list: [ti.field(...), ti.field(...), ...]
        """
        self.params_list = params_list

        # taichi field -> torch tensor
        self.torch_params = []
        for p in params_list:
            arr = p.to_numpy()
            t = torch.nn.Parameter(torch.tensor(arr, dtype=torch.float32))
            self.torch_params.append(t)

        self.optimizer = torch.optim.Adam(self.torch_params, lr=lr, betas=betas, eps=eps)

    def step(self):
        # Taichi -> Torch
        self.sync_param_from_taichi()

        # Torch
        self.optimizer.step()
        self.optimizer.zero_grad()

        # Torch -> Taichi
        self.sync_param_to_taichi()

    def zero_grad(self):
        for p in self.params_list:
            p.grad.fill(0)

    def sync_param_from_taichi(self):
        for torch_param, taichi_param in zip(self.torch_params, self.params_list):
            torch_param.grad = torch.tensor(taichi_param.grad.to_numpy(), dtype=torch.float32)
            torch_param.data = torch.tensor(taichi_param.to_numpy(), dtype=torch.float32)

    def sync_param_to_taichi(self):
        for taichi_param, torch_param in zip(self.params_list, self.torch_params):
            taichi_param.from_numpy(torch_param.detach().cpu().numpy())
