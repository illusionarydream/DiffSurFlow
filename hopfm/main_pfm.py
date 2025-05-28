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
    parser.add_argument("--truncated_steps", type=int, default=1e6, help="Number of truncated steps for the simulation.")
    args = parser.parse_args()
    return args


# main function
def main():

    # Create necessary directories
    build_directory(config)

    # Parse command line arguments
    args = parse_args()

    # create simulation objects
    sim = Simulator(config)

    # start simulation
    sim.run(truncated_steps=args.truncated_steps)
    # sim.grid_search()

    # ? debug
    # ti.profiler.print_kernel_profiler_info("trace")


if __name__ == "__main__":
    print("[Main] Begin")
    main()
    print("[Main] Complete")
