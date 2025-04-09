import os
import re
import subprocess
import argparse
from pathlib import Path


# === 配置参数 ===
def parse_args():
    parser = argparse.ArgumentParser(description="Batch render all frames with visualize_field.py")

    parser.add_argument("-d", "--data-dir", required=True, help="Path to the data directory")
    parser.add_argument("-f", "--field-name", required=True, help="Field name (e.g., grid/grid_velocity)")
    parser.add_argument("-l", "--field-layer", required=True, help="Field layer (e.g., u, v, etc.)")
    parser.add_argument("-s", "--start-frame", type=int, default=0, help="Start frame index (default: 0)")
    parser.add_argument("-e", "--end-frame", type=int, help="End frame index (default: all frames)")

    return parser.parse_args()


def main():
    # 获取传参
    args = parse_args()

    data_dir = args.data_dir
    field_name = args.field_name
    field_layer = args.field_layer
    start_frame = args.start_frame
    end_frame = args.end_frame

    # === 按间隔渲染帧 ===
    for idx in range(start_frame, end_frame):
        print(f"[INFO] Rendering frame index {idx}")
        subprocess.run(
            [
                "python",
                "visualize_field.py",
                "-d",
                data_dir,
                "-f",
                field_name,
                "-l",
                field_layer,
                "-i",
                str(idx),
                "-s",
                "True",
            ]
        )


if __name__ == "__main__":
    main()
