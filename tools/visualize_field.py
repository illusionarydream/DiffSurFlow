import numpy as np
import matplotlib.pyplot as plt
import argparse


def load_velocity_field(file_path, label="u"):
    """
    Loads a 2D velocity field from a NumPy .npy file that contains a dictionary.

    Parameters:
        file_path (str): Path to the .npy file.

    Returns:
        np.ndarray: A (rows, cols, 2) array representing velocity vectors.
    """
    data = np.load(file_path, allow_pickle=True).item()  # Load as dictionary
    u = data[label]

    return u.transpose(1, 0, 2)[:30, :30, :]  # Transpose to (rows, cols, 2) and slice to 50x50


def plot_velocity_field(velocity_field):
    """
    Plots the velocity field using a color map and displays velocity values on mouse click.

    Parameters:
        velocity_field (np.ndarray): A (rows, cols, 2) array representing velocity vectors.
    """
    # Compute the velocity magnitude
    velocity_magnitude = np.linalg.norm(velocity_field, axis=-1)

    fig, ax = plt.subplots(figsize=(10, 6))
    cax = ax.imshow(velocity_magnitude, cmap="jet", origin="lower")  # Use 'jet' colormap for visualization
    # fig.colorbar(cax, label="Velocity Magnitude")  # Add colorbar

    ax.set_title("Velocity Magnitude Colormap")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    # Create an initial text element to update dynamically
    text = ax.text(0, 0, "", color="white", fontsize=12, bbox=dict(facecolor="black", alpha=0.5, edgecolor="white"))

    def on_click(event):
        """
        Callback function to update the text dynamically with velocity values when clicked.
        """
        if event.inaxes == ax:  # Ensure click is inside the plot
            ix, iy = int(event.xdata), int(event.ydata)
            if 0 <= ix < velocity_field.shape[1] and 0 <= iy < velocity_field.shape[0]:
                velocity = velocity_field[iy, ix]  # (row, column) indexing

                # Update the text position and content
                text.set_position((ix, iy))
                text.set_text(f"({velocity[0]:.2f}, {velocity[1]:.2f})")

                # Refresh only the text
                fig.canvas.draw_idle()

    # Connect the click event to the function
    fig.canvas.mpl_connect("button_press_event", on_click)

    plt.show()


# Example usage
if __name__ == "__main__":
    paser = argparse.ArgumentParser()
    paser.add_argument("-i", type=str, default="0", help="The index of the file to visualize.")
    paser.add_argument("-l", type=str, default="u", help="The label of the field to visualize.")
    args = paser.parse_args()

    # father_dir = "/mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-square-valid/"
    # father_dir = "/mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-square-error/"
    father_dir = "/mnt/data/quanyuhao/ho-particle-flow-maps/hopfm/logs/wind-256x256-square-tmp/"
    # father_dir = "../hopfm/logs/"
    file_path = father_dir + "grid/grid_velocity_" + args.i + ".npy"
    if args.l != "u":
        file_path = father_dir + "backward/mac_u_grad_" + args.i + ".npy"
    velocity_data = load_velocity_field(file_path, args.l)
    plot_velocity_field(velocity_data)
