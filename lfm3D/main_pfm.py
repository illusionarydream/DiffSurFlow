from hyperparameters import *
from pfm_simulation import *

import os
import json
import argparse

# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# pa
ti.init(
    arch=ti.gpu,
    device_memory_GB=4,
    debug=False,
    # kernel_profiler=True,
)


# ? debug
print_gpu_memory("taichi init")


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
    parser.add_argument("--file_path", type=str, default=None, help="Path to the file to load the simulation state from.")
    args = parser.parse_args()
    return args


# main function
def main():
    # Parse command line arguments
    args = parse_args()

    # Create necessary directories
    config = define_config(exp_name=args.exp_name, use_trick=args.use_trick)
    # ? debug: add extension to config
    config["file_path"] = args.file_path

    build_directory(config)

    # create simulation objects
    sim = Simulator(config)

    # start simulation
    sim.run()
    # sim.grid_search()


if __name__ == "__main__":
    print("[Main] Begin")
    main()
    print("[Main] Complete")
