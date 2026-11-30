// Unit tests for viewer/src/cam_math.js (pure math, no three.js).
// Run: node extra_tests/cam_math.test.mjs   (exit 0 = pass)
import { verticalFov, horizontalFov, viewerFovDeg, camToWorld,
  percentileDistance, frustumLength } from '../viewer/src/cam_math.js';

let failed = 0;
function eq(name, got, want, eps = 1e-9) {
  const ok = Math.abs(got - want) <= eps;
  if (!ok) { console.error(`FAIL ${name}: got ${got}, want ${want}`); failed++; }
}

// --- intrinsics -> FOV (synth cameras: 320x240, fx = fy = 160/tan(30deg),
// so the 60 deg FOV is horizontal; vertical is 2*atan(120/fx))
const fx = 320 / 2 / Math.tan(Math.PI / 6);
const vfov = 2 * Math.atan(120 / fx) * 180 / Math.PI;
const K = [[fx, 0, 160], [0, fx, 120], [0, 0, 1]];
eq('verticalFov', verticalFov(K, 240) * 180 / Math.PI, vfov, 1e-9);
eq('horizontalFov', horizontalFov(K, 320) * 180 / Math.PI, 60, 1e-9);

// viewer exactly as wide as the frame -> webcam vfov
eq('viewerFovDeg equal aspect', viewerFovDeg(K, 320, 240, 320 / 240), vfov, 1e-9);
// narrower viewer -> hfov preserved
const hf = horizontalFov(K, 320);
eq('viewerFovDeg narrow', viewerFovDeg(K, 320, 240, 1.0),
  2 * Math.atan(Math.tan(hf / 2) / 1.0) * 180 / Math.PI, 1e-9);
// wider viewer -> vfov kept
eq('viewerFovDeg wide', viewerFovDeg(K, 320, 240, 2.0), vfov, 1e-9);
// broken intrinsics -> fallback
eq('viewerFovDeg bad K', viewerFovDeg([[0, 0, 0], [0, 0, 0], [0, 0, 1]], 320, 240, 1.5), 50, 1e-9);
eq('viewerFovDeg no fy', viewerFovDeg([[fx, 0, 160], [0, 0, 120], [0, 0, 1]], 320, 240, 1.5), 50, 1e-9);

// --- K/R/t -> viewer pose
// camera looking along world -x with image-up = world +y:
// rows of R are the cam axes in world: x=(0,0,-1), y=(0,-1,0), z=(-1,0,0)
const R = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]];
const t = [3, 0, 0];               // t = -R C  ->  C = (0,0,3)
const { rot, center } = camToWorld({ R, t });
eq('center x', center[0], 0); eq('center y', center[1], 0); eq('center z', center[2], 3);
// columns of rot are viewer axes in world: right=R row0, up=-R row1, back=-R row2
eq('right.x', rot[0], 0); eq('right.y', rot[3], 0); eq('right.z', rot[6], -1);
eq('up.x', rot[1], 0); eq('up.y', rot[4], 1); eq('up.z', rot[7], 0);
eq('back.x', rot[2], 1); eq('back.y', rot[5], 0); eq('back.z', rot[8], 0);
// forward = -(column 2) = (-1,0,0) = R row 2; axes orthonormal
let s = 0;
for (let i = 0; i < 3; i++) s += rot[i] * rot[i] + rot[3 + i] * rot[3 + i] + rot[6 + i] * rot[6 + i];
eq('axes unit', s, 3, 1e-12);

// --- percentile distance / frustum length (nearest-rank percentiles)
const centers = new Float32Array(30);
for (let i = 0; i < 10; i++) { centers[3 * i] = i + 1; }   // 1..10 along x
eq('percentile 0.5', percentileDistance(centers, [0, 0, 0], 0.5), 6, 1e-9);
eq('percentile 0.25', percentileDistance(centers, [0, 0, 0], 0.25), 3, 1e-9);
eq('percentile missing point', percentileDistance(centers, null, 0.5), 0, 1e-9);
// camera far away: median distance huge -> clamped to 2.5 * scene radius
eq('frustumLength far clamp', frustumLength(centers, [1000, 0, 0], 2), 5, 1e-9);
// camera inside the cloud: median 2.5 clamped up to 0.35 * radius
eq('frustumLength near clamp', frustumLength(centers, [5.5, 0, 0], 10), 3.5, 1e-9);
// unclamped middle ground
eq('frustumLength mid', frustumLength(centers, [0, 0, 0], 5), 6, 1e-9);

if (failed) { console.error(`${failed} cam_math test(s) failed`); process.exit(1); }
console.log('cam_math: all tests passed');
