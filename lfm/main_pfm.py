from hyperparameters import *
from pfm_simulation import *
from gpu_monitor import GPUMemoryMonitor

import os
import json
import argparse

# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



# pa
ti.init(
    arch=ti.gpu,
    # device_memory_GB=45,
    # debug=False,
    # kernel_profiler=True,
)


def build_directory(config):
    # Create necessary directories
    os.makedirs(config["logsdir"], exist_ok=True)
    remove_everything_in(config["logsdir"])
    for key, path in config.items():
        if key.endswith("dir") and key != "logsdir":
            os.makedirs(path, exist_ok=True)

    json_file = config.get("json_file")
    if json_file:
        with open(json_file, "w") as f:
            json.dump(config, f, indent=4)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the PFM simulation with specified configurations.")
    parser.add_argument("--exp_name", type=str, default="diffpfm", help="Name of the experiment for logging and saving results.")
    parser.add_argument("--use_trick", action="store_true", help="Use trick for the simulation.")
    parser.add_argument("--use_fast_recover", action="store_true", help="Use fast recovery for the simulation.")
    parser.add_argument("--file_path", type=str, default=None, help="Path to the file to load the simulation state from.")
    # DIY parameters
    parser.add_argument("--diy1", type=float, default=0.0, help="Custom parameter diy1.")
    parser.add_argument("--diy2", type=float, default=0.0, help="Custom parameter diy2.")
    parser.add_argument("--diy3", type=float, default=0.0, help="Custom parameter diy3.")
    args = parser.parse_args()
    return args


# main function
def main():
    # Parse command line arguments
    args = parse_args()

    # Create necessary directories
    config = define_config(exp_name=args.exp_name)
    # * Add extension to config
    config["use_trick"] = args.use_trick
    config["use_fast_recover"] = args.use_fast_recover
    config["file_path"] = args.file_path
    config["diy1"] = args.diy1
    config["diy2"] = args.diy2
    config["diy3"] = args.diy3

    config["coarse_scale"] = int(args.diy1 + eps)
    config["learning_rate"] = args.diy2

    build_directory(config)
    

    # create simulation objects
    sim = Simulator(config)

    # GPU memory monitor
    monitor = GPUMemoryMonitor(
        device_id=int(os.environ.get("CUDA_VISIBLE_DEVICES")),
        interval=1.0,
        log_path=os.path.join(config["logsdir"], "runtime_memory.json"),
    )
    monitor.start()

    # start simulation
    sim.run()
    # sim.run_grid()
    # sim.grid_search()
    # sim.run_cma_es()
    # sim.run_bo()
    # sim.test()

    monitor.stop()


if __name__ == "__main__":
    print("[Main] Begin")
    main()
    print("[Main] Complete")
