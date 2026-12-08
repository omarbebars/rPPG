import csv
import os
import cv2
import numpy as np
import time
from collections import deque

from camera import Webcam
from roi import FaceROI, REGIONS
from rppg_algorithms import RPPGAlgorithms
from plotter import SignalPlotter

# --- Configuration ---
WINDOW_SIZE_SEC = 10
MAX_GAP_SEC = 0.5        # longer gap in samples (face lost / motion) -> restart the window
MOTION_THRESHOLD = 10    # max per-frame jump in mean colour (0-255) before a frame is rejected
METHOD = "CHROM"
PLOT_LEN = int(WINDOW_SIZE_SEC * 30)
RECORDINGS_DIR = "recordings"


def start_recording():
    """Opens a new CSV: unix_time + mean B,G,R per region, one row per frame with a face."""
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    path = os.path.join(RECORDINGS_DIR, time.strftime("%Y%m%d_%H%M%S") + ".csv")
    f = open(path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["unix_time"] + [f"{r}_{c}" for r in REGIONS for c in "bgr"])
    print(f"Recording to {path}")
    return f, writer


def main():
    cam = Webcam(0)
    face_roi = FaceROI()
    plotter = SignalPlotter(width=600, height=250, max_len=PLOT_LEN)

    # Buffers are trimmed by time span, not frame count, so the window is
    # WINDOW_SIZE_SEC regardless of the camera's real frame rate.
    rgb_buffer = deque()
    timestamps = deque()
    vis_green = deque(maxlen=PLOT_LEN)
    vis_pulse = []

    print(f"Starting rPPG using {METHOD} method...")

    bpm_display = 0.0
    last_bpm_update = 0
    prev_mean = None
    rec_file, rec_writer = None, None

    while True:
        frame = cam.get_frame()
        if frame is None:
            break

        current_time = time.perf_counter()

        # 1-2. ROI and mean colour [B, G, R] over forehead + cheeks
        mean_color, hulls, region_means = face_roi.get_roi(frame)

        # Raw log (before motion rejection) so evaluation can replay everything offline
        if rec_writer and mean_color is not None:
            rec_writer.writerow([f"{time.time():.4f}"] + [f"{v:.4f}" for m in region_means.values() for v in m])

        if mean_color is None:
            prev_mean = None
        else:
            cv2.polylines(frame, hulls, True, (0, 255, 0), 1, cv2.LINE_AA)

            # 3. Motion Rejection: compare against the previous *frame*, not the last
            # accepted sample, so a lasting lighting change can't lock rejection on.
            valid_sample = prev_mean is None or not np.any(np.abs(mean_color - prev_mean) > MOTION_THRESHOLD)
            prev_mean = mean_color
            if not valid_sample:
                cv2.putText(frame, "MOTION DETECTED", (10, 105),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if valid_sample:
                # Don't interpolate across a long gap (face lost, sustained motion).
                if timestamps and current_time - timestamps[-1] > MAX_GAP_SEC:
                    rgb_buffer.clear()
                    timestamps.clear()

                rgb_buffer.append(mean_color)
                timestamps.append(current_time)
                while timestamps[-1] - timestamps[0] > WINDOW_SIZE_SEC:
                    rgb_buffer.popleft()
                    timestamps.popleft()

                vis_green.append(mean_color[1])

                # 4. Heart rate, once the window is full, at most once per second
                window_full = timestamps[-1] - timestamps[0] >= WINDOW_SIZE_SEC * 0.95
                if window_full and current_time - last_bpm_update > 1.0:
                    process = RPPGAlgorithms.process_green if METHOD == "GREEN" else RPPGAlgorithms.process_chrom
                    bpm, vis_pulse = process(rgb_buffer, list(timestamps))

                    if bpm is not None:
                        # Exponential moving average
                        alpha = 0.2
                        bpm_display = bpm if bpm_display == 0 else alpha * bpm + (1 - alpha) * bpm_display

                    last_bpm_update = current_time

        # 5. Update Plots
        plot_frame = plotter.update(vis_green, vis_pulse, f"Filtered {METHOD}")
        cv2.imshow("Real-time Signals", plot_frame)

        # 6. Display Main Info
        cv2.putText(frame, f"Method: {METHOD}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        bpm_text = f"HR: {bpm_display:.1f} BPM"
        color = (0, 255, 0) if bpm_display > 40 else (0, 0, 255)
        cv2.putText(frame, bpm_text, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        if rec_writer:
            cv2.putText(frame, "REC", (frame.shape[1] - 70, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow('rPPG Monitor', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):  # toggle recording
            if rec_file:
                rec_file.close()
                rec_file, rec_writer = None, None
                print("Recording stopped")
            else:
                rec_file, rec_writer = start_recording()

    if rec_file:
        rec_file.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
