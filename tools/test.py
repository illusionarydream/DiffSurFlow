class Simulator:
    def __init__(self, config):
        for key, value in config.items():
            setattr(self, key, value)  # 动态设置属性


# 示例配置
config = {"dim": 2, "res": [1024, 256], "exp_name": "2D_leapfrog_1024x256", "total_steps": 100}

sim = Simulator(config)
print(sim.dim)  # 输出: 2
print(sim.res)  # 输出: [1024, 256]
print(sim.exp_name)  # 输出: "2D_leapfrog_1024x256"
