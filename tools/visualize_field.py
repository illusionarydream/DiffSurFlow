import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def load_velocity_field(file_path, label="u"):
    data = np.load(file_path, allow_pickle=True).item()
    u = data[label]

    if u.ndim == 3:
        return u.transpose(1, 0, 2)  # shape: (cols, rows, 2)
        # return u.transpose(1, 0, 2)[30:60, 100:]  # shape: (cols, rows, 2)
    elif u.ndim == 2:
        return u.transpose(1, 0)  # shape: (cols, rows)
        # return u.transpose(1, 0)[30:60, 100:]  # shape: (cols, rows)

    assert False, f"Unsupported velocity field shape: {u.shape}"


def plot_velocity_field(velocity_field, show_quiver=True, save_fig=False, file_path=None):
    # 自动处理标量场：扩展为只有 x 分量的矢量场
    if velocity_field.ndim == 2:
        velocity_field = np.stack([velocity_field, np.zeros_like(velocity_field)], axis=-1)
        scalar_field = True
    elif velocity_field.ndim == 3 and velocity_field.shape[-1] == 2:
        scalar_field = False
    else:
        raise ValueError(f"Unsupported field shape: {velocity_field.shape}")

    velocity_magnitude = np.linalg.norm(velocity_field, axis=-1)

    k = velocity_field.shape[1] / velocity_field.shape[0]
    fig_height = velocity_field.shape[0] / 32
    fig_height = min(max(fig_height, 8), 16)
    fig_width = fig_height * k
    fig, ax = plt.subplots(figsize=(fig_width + 1, fig_height + 1))
    cax = ax.imshow(velocity_magnitude, cmap="jet", origin="lower")

    cbar = fig.colorbar(cax, ax=ax, label="Velocity Magnitude")
    cbar.ax.tick_params(labelsize=10)

    ax.set_title("Velocity Magnitude Field")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    text = ax.text(5, 5, "", color="white", fontsize=10, bbox=dict(facecolor="black", alpha=0.7, edgecolor="white"), visible=False)
    clicked_point = [None]

    if show_quiver and not scalar_field:
        step = max(min(velocity_field.shape[0] // 20, 10), 1)
        Y, X = np.mgrid[0 : velocity_field.shape[0] : step, 0 : velocity_field.shape[1] : step]
        U = velocity_field[::step, ::step, 0]
        V = velocity_field[::step, ::step, 1]

        # 箭头长度归一化（防止箭头太长）
        magnitude = np.linalg.norm(np.stack([U, V], axis=-1), axis=-1)
        max_magnitude = np.max(magnitude)

        # 设置最大箭头长度（单位长度内最多这么长）
        max_arrow_length = 2.0  # 上限
        normalized_scale = max_magnitude / max_arrow_length if max_magnitude > 0 else 1

        # 调整箭头的粗细
        arrow_width = 0.003  # 越小越细

        ax.quiver(X, Y, U, V, color="white", scale=normalized_scale, width=arrow_width, scale_units="xy")

    def format_velocity(x, y):
        ix, iy = int(x), int(y)
        if 0 <= ix < velocity_field.shape[1] and 0 <= iy < velocity_field.shape[0]:
            v = velocity_field[iy, ix]
            if not scalar_field:
                return f"({ix},{iy}): ({v[0]:.2f}, {v[1]:.2f})"
            else:
                return f"({ix},{iy}): {v[0]:.2f}"
        return ""

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return

        x, y = event.xdata, event.ydata

        # 边界控制：偏移值
        dx, dy = 10, 10
        text_x = min(x + dx, velocity_field.shape[1] - 50)
        text_y = min(y + dy, velocity_field.shape[0] - 10)

        # 更新文字
        text.set_position((text_x, text_y))
        text.set_text(format_velocity(x, y))
        text.set_visible(True)

        # 清除旧点，画新点
        if clicked_point[0] is not None:
            clicked_point[0].remove()
        clicked_point[0] = ax.plot(x, y, marker="o", color="black", markersize=6)[0]

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.tight_layout()

    if save_fig:
        # use the same name as the input file
        if file_path is None:
            raise ValueError("File path is required to save the figure.")
        plt.savefig(file_path, dpi=300)
        print(f"Figure saved to {file_path}")
    else:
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
    parser.add_argument("-s", "--save", type=bool, default=False, help="Save the figure")
    parser.add_argument("--no-quiver", action="store_true", help="Disable quiver arrows")
    args = parser.parse_args()

    file_path = resolve_file_path(args.dir, args.file, args.index)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    vel_data = load_velocity_field(file_path, args.label)
    plot_velocity_field(
        vel_data,
        show_quiver=not args.no_quiver,
        save_fig=args.save,
        file_path=file_path.replace(".npy", ".png"),
    )
