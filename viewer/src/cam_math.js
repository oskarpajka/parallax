/** Pure camera math with no three.js dependency (unit-testable under node):
 *  FOV from OpenCV intrinsics and viewer pose from world->camera K/R/t.
 *
 * Conventions (parallax/types.py): R, t are world->camera, OpenCV style — the
 * camera looks along +z_cam with y_cam down. The viewer camera looks along
 * -z with y up, so cam->world rotation is  M = R^T * diag(1, -1, -1):
 * viewer x = cam x (right), viewer y = -cam y (up), viewer z = -cam z (back).
 */

/** Vertical FOV in radians from intrinsics: 2*atan(H / 2fy). NaN if invalid. */
export function verticalFov(K, height) {
  if (!K || !(K[1][1] > 0) || !(height > 0)) return NaN;
  return 2 * Math.atan((height / 2) / K[1][1]);
}

/** Horizontal FOV in radians: 2*atan(W / 2fx). NaN if invalid. */
export function horizontalFov(K, width) {
  if (!K || !(K[0][0] > 0) || !(width > 0)) return NaN;
  return 2 * Math.atan((width / 2) / K[0][0]);
}

/** FOV in degrees for a viewer that must show the whole webcam frame: the
 *  webcam's vertical FOV when the viewer is at least as wide as the frame,
 *  otherwise widened so the horizontal FOV is preserved on a narrow viewer.
 *  Falls back to 50 when the intrinsics are unusable. */
export function viewerFovDeg(K, width, height, viewerAspect) {
  const vf = verticalFov(K, height);
  if (!isFinite(vf)) return 50;
  const camAspect = width / height;
  if (isFinite(viewerAspect) && viewerAspect > 0 && viewerAspect < camAspect) {
    const hf = horizontalFov(K, width);
    if (!isFinite(hf)) return 50;
    return (2 * Math.atan(Math.tan(hf / 2) / viewerAspect)) * 180 / Math.PI;
  }
  return vf * 180 / Math.PI;
}

/** Cam->world rotation (row-major flat 9) + camera center from K/R/t. */
export function camToWorld(cam) {
  const R = cam.R, t = cam.t;
  // M = R^T * diag(1,-1,-1): row i of M is (R[0][i], -R[1][i], -R[2][i])
  const rot = [
    R[0][0], -R[1][0], -R[2][0],
    R[0][1], -R[1][1], -R[2][1],
    R[0][2], -R[1][2], -R[2][2],
  ];
  const center = [
    -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
    -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
    -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]),
  ];
  return { rot, center };
}

/** p-th percentile (0..1) of the distance from `point` to the splat centers
 *  (Float32Array(3N)), sampled for large clouds. 0 when unusable. */
export function percentileDistance(centers, point, p = 0.5) {
  const n = centers ? centers.length / 3 : 0;
  if (!n || !point) return 0;
  const stride = Math.max(1, Math.floor(n / 4096));
  const ds = [];
  for (let i = 0; i < n; i += stride) {
    const dx = centers[3 * i] - point[0];
    const dy = centers[3 * i + 1] - point[1];
    const dz = centers[3 * i + 2] - point[2];
    ds.push(dx * dx + dy * dy + dz * dz);
  }
  ds.sort((a, b) => a - b);
  const q = ds[Math.min(ds.length - 1, Math.max(0, Math.round(p * (ds.length - 1))))];
  return Math.sqrt(q || 0);
}

/** Frustum gizmo length for a camera: median distance from the camera to the
 *  splat cloud, clamped to a sane fraction of the scene radius so far-away
 *  webcams do not draw pyramids that dwarf the scene. */
export function frustumLength(centers, point, sceneRadius) {
  const d = percentileDistance(centers, point, 0.5);
  if (!(d > 0)) return Math.max(0.5 * sceneRadius, 1e-3);
  return Math.min(Math.max(d, 0.35 * sceneRadius), 2.5 * sceneRadius);
}
