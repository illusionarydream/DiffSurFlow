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


def load_images(input_pattern, start_number=0, end_number=None, resize_side=None, side_mode="width"):
    images = []
    index = start_number
    while True:
        if end_number is not None and index > end_number:
            break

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
    return images


def create_gif(images, output_file, frame_rate, loop):
    duration = 1 / frame_rate
    imageio.mimsave(output_file, images, duration=duration, loop=loop)
    print(f"GIF created successfully: {output_file}")


def create_mp4(images, output_file, frame_rate):
    if not output_file.lower().endswith(".mp4"):
        raise ValueError("MP4 output filename must end with .mp4")

    writer = imageio.get_writer(output_file, format="ffmpeg", fps=frame_rate, codec="libx264", quality=8)
    for frame in images:
        writer.append_data(frame)
    writer.close()
    print(f"MP4 created successfully: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a GIF or MP4 animation")
    parser.add_argument("-i", "--input", type=str, default="%04d.png", help="Input image format, e.g., '%%04d.png'")
    parser.add_argument("-s", "--start-number", type=int, default=0, help="Starting index for input images")
    parser.add_argument("-e", "--end-number", type=int, help="End index for input images")
    parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output filename (extension should be .gif or .mp4)")
    parser.add_argument("-f", "--fps", type=int, default=10, help="Frame rate (frames per second)")
    parser.add_argument("-l", "--loop", type=int, default=0, help="Number of loops for GIF (0 = infinite)")
    parser.add_argument("--resize-side", type=int, help="Resize one side of image (keep aspect ratio)")
    parser.add_argument("--side-mode", choices=["width", "height"], default="width", help="Which side to resize (default: width)")

    args = parser.parse_args()
    images = load_images(args.input, args.start_number, args.end_number, args.resize_side, args.side_mode)

    if not images:
        exit()

    if args.output.lower().endswith(".gif"):
        create_gif(images, args.output, args.fps, args.loop)
    elif args.output.lower().endswith(".mp4"):
        create_mp4(images, args.output, args.fps)
    else:
        print("Unsupported output format. Please use .gif or .mp4")
