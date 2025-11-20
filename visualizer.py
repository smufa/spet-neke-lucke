import sacn
import tkinter as tk
from tkinter import Canvas
import argparse
import tkinter as tk
from tkinter import Canvas

# Constants
SQUARE_SIZE = 5

class DMXVisualizer:
    def __init__(self, root, rgb_channels, universe, is_vertical=False):
        self.root = root
        self.rgb_channels = rgb_channels
        self.is_vertical = is_vertical
        self.root.title(f"{universe}")

        if self.is_vertical:
            self.window_width = SQUARE_SIZE
            self.window_height = rgb_channels * SQUARE_SIZE
        else:
            self.window_width = rgb_channels * SQUARE_SIZE
            self.window_height = SQUARE_SIZE

        self.root.geometry(f"{self.window_width}x{self.window_height}")

        self.canvas = Canvas(root, width=self.window_width, height=self.window_height)
        self.canvas.pack()

        self.squares = []
        for i in range(rgb_channels):
            if self.is_vertical:
                x1 = 0
                y1 = i * SQUARE_SIZE
                x2 = SQUARE_SIZE
                y2 = y1 + SQUARE_SIZE
            else:
                x1 = i * SQUARE_SIZE
                y1 = 0
                x2 = x1 + SQUARE_SIZE
                y2 = SQUARE_SIZE
            square = self.canvas.create_rectangle(x1, y1, x2, y2, fill="black")
            self.squares.append(square)

    def update_squares(self, dmx_data):
        for i in range(self.rgb_channels):
            if i * 3 + 2 < len(dmx_data):
                r = dmx_data[i * 3]
                g = dmx_data[i * 3 + 1]
                b = dmx_data[i * 3 + 2]
                color = f"#{r:02x}{g:02x}{b:02x}"
                self.canvas.itemconfig(self.squares[i], fill=color)

def main(universe, rgb_channels, is_vertical):
    root = tk.Tk()
    visualizer = DMXVisualizer(root, rgb_channels, universe, is_vertical)

    receiver = sacn.sACNreceiver()
    receiver.start()  # start the receiving thread

    @receiver.listen_on('universe', universe=universe)  # listens on specified universe
    def callback(packet):
        visualizer.update_squares(packet.dmxData)

    # optional: if multicast is desired, join with the universe number as parameter
    receiver.join_multicast(universe)

    root.mainloop()

    # optional: if multicast was previously joined
    receiver.leave_multicast(universe)

    receiver.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DMX LED Visualizer")
    parser.add_argument("--universe", type=int, default=1, help="sACN universe to listen to")
    parser.add_argument("--channels", type=int, default=50, help="Number of RGB channels (LEDs)")
    parser.add_argument("--vertical", action="store_true", help="Display LEDs vertically")

    args = parser.parse_args()

    main(args.universe, args.channels, args.vertical)
