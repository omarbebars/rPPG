import cv2
import mediapipe as mp
import numpy as np

# MediaPipe FaceMesh landmark indices per skin region. Order doesn't matter:
# each region is drawn as the convex hull of its points.
REGIONS = {
    "forehead": [10, 338, 297, 299, 151, 69, 67, 109],
    "right_cheek": [50, 101, 36, 205, 187, 123, 116, 117, 118],
    "left_cheek": [280, 330, 266, 425, 411, 352, 345, 346, 347],
}
MIN_PIXELS = 300  # below this the face is too small/occluded to trust


class FaceROI:
    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5
        )
        self.indices = sorted({i for idx in REGIONS.values() for i in idx})

        # Smoothing of landmark pixel positions to reduce jitter
        self.prev_pts = None
        self.alpha = 0.7  # higher = smoother but more lag

    def get_roi(self, frame):
        """Returns (mean_bgr, hulls, region_means) over forehead + both cheeks,
        or (None, None, None). region_means maps region name -> mean BGR."""
        h, w = frame.shape[:2]
        results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if not results.multi_face_landmarks:
            self.prev_pts = None
            return None, None, None

        lms = results.multi_face_landmarks[0].landmark
        pts = np.array([[lms[i].x * w, lms[i].y * h] for i in self.indices])

        if self.prev_pts is None:
            self.prev_pts = pts
        else:
            self.prev_pts = self.alpha * self.prev_pts + (1 - self.alpha) * pts

        lookup = dict(zip(self.indices, self.prev_pts.astype(np.int32)))
        hulls = [cv2.convexHull(np.array([lookup[i] for i in idx])) for idx in REGIONS.values()]

        region_means, counts = {}, []
        for name, hull in zip(REGIONS, hulls):
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [hull], 255)
            counts.append(cv2.countNonZero(mask))
            region_means[name] = np.array(cv2.mean(frame, mask=mask)[:3])

        if sum(counts) < MIN_PIXELS:
            return None, None, None

        # Pixel-weighted average == mean over the union (regions don't overlap)
        mean_bgr = np.average(list(region_means.values()), axis=0, weights=counts)
        return mean_bgr, hulls, region_means
