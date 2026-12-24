// Where the arm stood in a picture, and where a camera sees it: the same sums as src/armcam/arm.py and camera.py.

export const times = (A, B) => A.map(row => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
export const apply = (A, v) => A.map(row => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
export const flipped = A => [0, 1, 2].map(i => A.map(row => row[i]));
export const plus = (a, b) => a.map((x, i) => x + b[i]);
export const minus = (a, b) => a.map((x, i) => x - b[i]);
export const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
export const cross = ([a, b, c], [x, y, z]) => [b * z - c * y, c * x - a * z, a * y - b * x];
export const rad = degrees => degrees * Math.PI / 180;

/** The rotation by an angle around a unit vector (Rodrigues' formula). */
export function turned([x, y, z], angle) {
  const s = Math.sin(angle), c = 1 - Math.cos(angle);
  return [[1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y],
    [c * x * y + s * z, 1 - c * (x * x + z * z), c * y * z - s * x],
    [c * x * z - s * y, c * y * z + s * x, 1 - c * (x * x + y * y)]];
}

/** Rotation and place of the base and the six links, for one row of the log. */
function links(arm, rule, row, zeros) {
  const poses = [{ R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], p: [0, 0, 0] }];
  arm.joints.forEach((joint, j) => {
    const [low, high] = joint.range_deg, { R, p } = poses[j];
    const angle = j < 5 ? rad(rule.sign[j] * (row[j] - rule.zero_deg[j] - zeros[j])) : rad(low + row[5] / 100 * (high - low));      // the gripper is logged in percent
    poses.push({ R: times(times(R, joint.rotation), turned(joint.axis, angle)), p: plus(p, apply(R, joint.position)) });
  });
  return poses;
}

/** One row of the log as the arm really stood: every joint gives way a little under the arm's own weight. */
function sagged(arm, rule, row, give) {
  const poses = links(arm, rule, row, [0, 0, 0, 0, 0]);
  const weights = arm.joints.map((joint, j) => ({ at: plus(poses[j + 1].p, apply(poses[j + 1].R, joint.balance)), pull: [0, 0, -9.81 * joint.mass] }));
  return row.map((logged, j) => {
    if (j > 4) return logged;
    const { R, p } = poses[j + 1], turning = weights.slice(j).reduce((sum, w) => plus(sum, cross(minus(w.at, p), w.pull)), [0, 0, 0]);
    return logged + give * dot(turning, apply(R, arm.joints[j].axis)) * rule.sign[j];
  });
}

/** The arm's 12 points in one picture, in meters from its base. */
export function placesAt({ arm, convention, log, fps }, { delay_ms: delay, zeros_deg: zeros, give }, frame) {
  const rule = arm.conventions[convention], row = Math.min(Math.max(frame - delay / 1000 * fps, 0), log.length - 1), i = Math.min(Math.floor(row), log.length - 2);
  const [one, two] = [i, i + 1].map(k => sagged(arm, rule, log[k], give)), poses = links(arm, rule, one.map((x, j) => x + (two[j] - x) * (row - i)), zeros);
  return arm.points.map(({ link, offset }) => plus(poses[link].p, apply(poses[link].R, offset)));
}

/** The pixel where a camera sees a place. */
export function pixelOf({ focal_px: focal, k1, size }, R, t, place) {
  const Y = plus(apply(R, place), t), z = Math.max(Y[2], .02), [x, y] = [Y[0] / z, Y[1] / z], bend = 1 + k1 * (x * x + y * y);
  return [focal * bend * x + size[0] / 2, focal * bend * y + size[1] / 2];
}

const PAIRS = [[10, 11], [0, 1], [2, 3], [4, 5], [7, 7]];        // the two sides of the base, shoulder, elbow and wrist, and the tip of the jaw

/** The arm as a line through its middle. */
export const spine = points => PAIRS.map(([a, b]) => points[a].map((x, i) => (x + points[b][i]) / 2));

/** The same line along the side that a camera sees: through the round faces of the joints. */
export const facing = (points, R, t) => PAIRS.map(pair => pair.map(k => points[k]).sort((a, b) => dot(R[2], a) - dot(R[2], b))[0]);
