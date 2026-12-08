import cv2
import numpy as np


class SignalPlotter:
    def __init__(self, width=600, height=200, max_len=300):
        self.width = width
        self.height = height
        self.max_len = max_len
        # Create a black canvas
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)

    def _normalize_and_scale(self, data, color):
        """Normalizes data to fit in the window and draws lines."""
        if len(data) < 2:
            return

        # Convert to numpy array
        y_data = np.array(data)

        # Normalize to 0-1 range to fit window
        # We use a local window normalization (min-max of current buffer)
        d_min = np.min(y_data)
        d_max = np.max(y_data)

        if d_max - d_min == 0:
            return

        # Scale to window height (leaving 10px padding)
        y_scaled = (y_data - d_min) / (d_max - d_min)
        y_coords = (self.height - 10) - (y_scaled * (self.height - 20))

        # Generate X coordinates
        x_step = self.width / self.max_len
        points = []

        for i in range(len(y_coords)):
            x = int(i * x_step)
            y = int(y_coords[i])
            points.append((x, y))

        # Draw the lines
        for i in range(1, len(points)):
            cv2.line(self.canvas, points[i - 1], points[i], color, 1, cv2.LINE_AA)

    def update(self, green_data, pulse_data, pulse_label="Filtered pulse"):
        # Reset canvas to black
        self.canvas[:] = 0

        # Draw Green Signal (in Green)
        # We take the last 'max_len' points
        g_slice = list(green_data)[-self.max_len:]
        self._normalize_and_scale(g_slice, (0, 255, 0))  # BGR: Green

        # Draw the filtered pulse signal the BPM is computed from (Magenta)
        c_slice = list(pulse_data)[-self.max_len:]
        self._normalize_and_scale(c_slice, (255, 0, 255))  # BGR: Magenta

        # Add Labels
        cv2.putText(self.canvas, "Raw Green", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(self.canvas, pulse_label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

        return self.canvas