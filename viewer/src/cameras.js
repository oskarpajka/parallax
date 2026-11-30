/** Camera math helpers: projector MVP matrices and frustum gizmo geometry.
 *
 * A "projector" maps world points to the frame's texture space:
 *   uv = (mvp * [p, 1]).xy / w * 0.5 + 0.5
 * scene.json may provide OpenGL-style matrices (projector.viewMatrix /
 * projectionMatrix, column-major); otherwise they are derived from the OpenCV
 * intrinsics K and world->camera R, t (see parallax/types.py):
 *   V = flip * [R|t], flip = diag(1, -1, -1, 1)   (OpenCV y-down/z-fwd -> GL y-up/z-back)
 *   P = [[2fx/W, 0, 1 - 2cx/W, 0], [0, 2fy/H, 2cy/H - 1, 0],
 *        [0, 0, -(f+n)/(f-n), -2fn/(f-n)], [0, 0, -1, 0]]
 */
import * as THREE from 'three';

export const CAM_COLORS = [
  [0.31, 0.64, 1.00], [1.00, 0.60, 0.27], [0.42, 0.85, 0.47], [0.90, 0.44, 0.90],
  [0.95, 0.85, 0.35], [0.35, 0.90, 0.88], [1.00, 0.45, 0.45], [0.65, 0.75, 1.00],
];

const NEAR = 0.05, FAR = 1000;


/** Column-major Float32Array(16) world->clip MVP for a scene camera. */
export function cameraMvp(cam) {
  if (cam.projector && cam.projector.viewMatrix && cam.projector.projectionMatrix) {
    const V = new THREE.Matrix4().fromArray(cam.projector.viewMatrix);
    const P = new THREE.Matrix4().fromArray(cam.projector.projectionMatrix);
    return new Float32Array(new THREE.Matrix4().multiplyMatrices(P, V).elements);
  }
  return new Float32Array(computeVP(cam.K, cam.R, cam.t, cam.width, cam.height).elements);
}


function computeVP(K, R, t, width, height) {
  const flip = new THREE.Matrix4().makeBasis(
    new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, -1));
  const Rt = new THREE.Matrix4().set(
    R[0][0], R[0][1], R[0][2], t[0],
    R[1][0], R[1][1], R[1][2], t[1],
    R[2][0], R[2][1], R[2][2], t[2],
    0, 0, 0, 1);
  const V = new THREE.Matrix4().multiplyMatrices(flip, Rt);
  const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2];
  const P = new THREE.Matrix4().set(
    2 * fx / width, 0, 1 - 2 * cx / width, 0,
    0, 2 * fy / height, 2 * cy / height - 1, 0,
    0, 0, -(FAR + NEAR) / (FAR - NEAR), -2 * FAR * NEAR / (FAR - NEAR),
    0, 0, -1, 0);
  return new THREE.Matrix4().multiplyMatrices(P, V);
}


/** Camera center in world coords: C = -R^T t. */
export function cameraCenter(cam) {
  const R = cam.R, t = cam.t;
  return new THREE.Vector3(
    -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
    -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
    -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]));
}


/** Frustum gizmo: pyramid from the camera center through the image corners,
 *  cut at `dist` (typ. median splat distance), as line-list vertices
 *  [x, y, z, r, g, b, a] * n. */
export function frustumLines(cam, dist, color) {
  const K = cam.K, R = cam.R;
  const C = cameraCenter(cam);
  const corners = [[0, 0], [cam.width, 0], [cam.width, cam.height], [0, cam.height]];
  const pts = corners.map(([u, v]) => {
    const d = new THREE.Vector3(
      (u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1).applyMatrix3(new THREE.Matrix3().set(
        R[0][0], R[1][0], R[2][0],
        R[0][1], R[1][1], R[2][1],
        R[0][2], R[1][2], R[2][2]));
    return C.clone().addScaledVector(d.normalize(), dist);
  });

  // image-up direction: world = -R^T * (0,1,0), i.e. minus the 2nd row of R
  const up = new THREE.Vector3(-R[1][0], -R[1][1], -R[1][2]);
  const topMid = pts[0].clone().add(pts[1]).multiplyScalar(0.5);
  const side = pts[0].distanceTo(pts[1]);
  const tip = topMid.clone().addScaledVector(up.normalize(), 0.22 * side);

  const [r, g, b] = color;
  const a = 0.9;
  const segs = [
    [C, pts[0]], [C, pts[1]], [C, pts[2]], [C, pts[3]],   // pyramid
    [pts[0], pts[1]], [pts[1], pts[2]], [pts[2], pts[3]], [pts[3], pts[0]],  // image plane
    [topMid, tip],                                        // up marker
  ];
  const out = new Float32Array(segs.length * 2 * 7);
  let o = 0;
  for (const [p, q] of segs) {
    out[o++] = p.x; out[o++] = p.y; out[o++] = p.z; out[o++] = r; out[o++] = g; out[o++] = b; out[o++] = a;
    out[o++] = q.x; out[o++] = q.y; out[o++] = q.z; out[o++] = r; out[o++] = g; out[o++] = b; out[o++] = a;
  }
  return out;
}
