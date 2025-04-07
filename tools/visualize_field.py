import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def load_velocity_field(file_path, label="u"):
    data = np.load(file_path, allow_pickle=True).item()
    u = data[label]
    return u.transpose(1, 0, 2)  # (rows, cols, 2)


def plot_velocity_field(velocity_field, show_quiver=True):
    velocity_magnitude = np.linalg.norm(velocity_field, axis=-1)

    fig, ax = plt.subplots(figsize=(12, 10))
    cax = ax.imshow(velocity_magnitude, cmap="jet", origin="lower")

    ax.set_title("Velocity Magnitude Field")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    # 用于点击显示文本
    text = ax.text(0, 0, "", color="white", fontsize=10, bbox=dict(facecolor="black", alpha=0.7, edgecolor="white"), visible=False)  # 初始不显示

    # 添加矢量箭头
    if show_quiver:
        step = max(min(velocity_field.shape[0] // 20, 10), 1)
        Y, X = np.mgrid[0 : velocity_field.shape[0] : step, 0 : velocity_field.shape[1] : step]
        U = velocity_field[::step, ::step, 0]
        V = velocity_field[::step, ::step, 1]

        # 调整 scale 使箭头长度更合适
        max_magnitude = np.max(np.linalg.norm(np.stack([U, V], axis=-1), axis=-1))
        scale = max_magnitude * 20 if max_magnitude > 0 else 1

        ax.quiver(X, Y, U, V, color="white", scale=scale)

    def format_velocity(x, y):
        ix, iy = int(x), int(y)
        if 0 <= ix < velocity_field.shape[1] and 0 <= iy < velocity_field.shape[0]:
            v = velocity_field[iy, ix]
            return f"({ix},{iy}): ({v[0]:.2f}, {v[1]:.2f})"
        return ""

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        text.set_position((event.xdata, event.ydata))
        text.set_text(format_velocity(event.xdata, event.ydata))
        text.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.tight_layout()
    plt.show()


def resolve_file_path(base_dir, file_name, index):
    return os.path.join(base_dir, f"{file_name}_{index}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--index", type=str, default="0", help="Index of the file")
    parser.add_argument("-f", "--file", type=str, default="grid/grid_velocity", help="File name")
    parser.add_argument("-l", "--label", type=str, default="u", help="Label in .npy dict")
    parser.add_argument(
        "-d", "--dir", type=str, default="/mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-2sphere-tmp/", help="Base directory"
    )
    parser.add_argument("--no-quiver", action="store_true", help="Disable quiver arrows")
    args = parser.parse_args()

    file_path = resolve_file_path(args.dir, args.file, args.index)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    vel_data = load_velocity_field(file_path, args.label)
    plot_velocity_field(vel_data, show_quiver=not args.no_quiver)
