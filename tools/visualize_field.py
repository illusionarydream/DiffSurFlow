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

    # 添加色条
    cbar = fig.colorbar(cax, ax=ax, label="Velocity Magnitude")
    cbar.ax.tick_params(labelsize=10)

    ax.set_title("Velocity Magnitude Field")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    # 初始不显示文本
    text = ax.text(5, 5, "", color="white", fontsize=10, bbox=dict(facecolor="black", alpha=0.7, edgecolor="white"), visible=False)

    # 用于保存当前点击的 scatter 点
    clicked_point = [None]

    if show_quiver:
        step = max(min(velocity_field.shape[0] // 20, 10), 1)
        Y, X = np.mgrid[0 : velocity_field.shape[0] : step, 0 : velocity_field.shape[1] : step]
        U = velocity_field[::step, ::step, 0]
        V = velocity_field[::step, ::step, 1]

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

        x, y = event.xdata, event.ydata

        # 更新文本位置和内容
        text.set_position((min(x + 10, velocity_field.shape[1] - 50), min(y + 10, velocity_field.shape[0] - 10)))
        text.set_text(format_velocity(x, y))
        text.set_visible(True)

        # 清除上一个点
        if clicked_point[0] is not None:
            clicked_point[0].remove()

        # 添加新点
        point = ax.plot(x, y, marker="o", color="black", markersize=6)[0]
        clicked_point[0] = point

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
