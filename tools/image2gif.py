import os
import imageio.v2 as imageio
import argparse


def create_gif(input_pattern, output_file, frame_rate, loop, start_number=0):
    # Get all matching images
    images = []
    index = start_number
    while True:
        filename = input_pattern % index  # Generate filenames like '0000.png'
        if not os.path.exists(filename):
            break
        images.append(imageio.imread(filename))
        index += 1

    if not images:
        print("No matching images found. Please check the filename format.")
        return

    # Create GIF
    duration = 1 / frame_rate  # Duration of each frame in seconds
    imageio.mimsave(output_file, images, duration=duration, loop=loop)
    print(f"GIF created successfully: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a GIF animation")
    parser.add_argument("-i", "--input", type=str, default="%04d.png", help="Input image format, e.g., '%%04d.png' for 0000.png, 0001.png ...")
    parser.add_argument("-s", "--start_number", type=int, default=0, help="Starting index for the input images")
    parser.add_argument("-o", "--output", type=str, default="output.gif", help="Output GIF filename")
    parser.add_argument("-f", "--framerate", type=int, default=10, help="Frame rate (frames per second)")
    parser.add_argument("-l", "--loop", type=int, default=0, help="Number of loops (0 for infinite loop)")

    args = parser.parse_args()
    create_gif(args.input, args.output, args.framerate, args.loop, args.start_number)
