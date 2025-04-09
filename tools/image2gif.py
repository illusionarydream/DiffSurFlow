import os
import imageio.v2 as imageio
import argparse
from PIL import Image
import numpy as np

def resize_keep_aspect(img, target_side, mode="width"):
    w, h = img.size
    if mode == "width":
        new_w = target_side
        new_h = int(h * (target_side / w))
    else:  # height
        new_h = target_side
        new_w = int(w * (target_side / h))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)

def create_gif(input_pattern, output_file, frame_rate, loop, start_number=0, resize_side=None, side_mode="width"):
    images = []
    index = start_number
    while True:
        filename = input_pattern % index
        if not os.path.exists(filename):
            break

        img = Image.open(filename)

        if resize_side is not None:
            img = resize_keep_aspect(img, resize_side, side_mode)

        images.append(np.array(img))
        index += 1

    if not images:
        print("No matching images found. Please check the filename format.")
        return

    duration = 1 / frame_rate
    imageio.mimsave(output_file, images, duration=duration, loop=loop)
    print(f"GIF created successfully: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a GIF animation")
    parser.add_argument("-i", "--input", type=str, default="%04d.png", help="Input image format, e.g., '%%04d.png'")
    parser.add_argument("-s", "--start_number", type=int, default=0, help="Starting index for input images")
    parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output GIF filename")
    parser.add_argument("-f", "--framerate", type=int, default=10, help="Frame rate (frames per second)")
    parser.add_argument("-l", "--loop", type=int, default=0, help="Number of loops (0 = infinite)")
    parser.add_argument("--resize-side", type=int, help="Resize one side of image (keep aspect ratio)")
    parser.add_argument("--side-mode", choices=["width", "height"], default="width", help="Which side to resize (default: width)")

    args = parser.parse_args()
    create_gif(args.input, args.output, args.framerate, args.loop, args.start_number, args.resize_side, args.side_mode)
