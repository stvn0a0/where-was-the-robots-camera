#include "arm.hpp"

#include <cmath>
#include <numbers>

double radians(double degrees) { return degrees * (std::numbers::pi / 180); }

Mat3 turn(const Vec3& axis, double angle) {        // Rodrigues' formula
    Mat3 k;
    k << 0, -axis.z(), axis.y(), axis.z(), 0, -axis.x(), -axis.y(), axis.x(), 0;
    return Mat3::Identity() + std::sin(angle) * k + (1 - std::cos(angle)) * k * k;
}

Angles model_angles(const Arm& arm, const Convention& rule, const Angles& log_deg, const PerJoint& zeros_deg) {
    Angles q;
    for (int j = 0; j < TURNING; ++j) q[j] = radians(rule.sign[j] * (log_deg[j] - rule.zero_deg[j] - zeros_deg[j]));
    q[5] = arm.range[5][0] + log_deg[5] / 100 * (arm.range[5][1] - arm.range[5][0]);
    return q;
}

Pose pose(const Arm& arm, const Angles& q) {
    Pose at;
    at.R[0].setIdentity();
    at.p[0].setZero();
    for (int j = 0; j < JOINTS; ++j) {
        at.p[j + 1] = at.p[j] + at.R[j] * arm.position[j];
        at.R[j + 1] = at.R[j] * arm.rotation[j] * turn(arm.axis[j], q[j]);
    }
    return at;
}

std::array<Vec3, POINTS> points(const Arm& arm, const Pose& at) {
    std::array<Vec3, POINTS> X;
    for (int k = 0; k < POINTS; ++k) X[k] = at.p[arm.link[k]] + at.R[arm.link[k]] * arm.offset[k];
    return X;
}

PerJoint load(const Arm& arm, const Convention& rule, const Angles& log_deg) {
    const Pose at = pose(arm, model_angles(arm, rule, log_deg, {}));
    PerJoint out;
    for (int j = 0; j < TURNING; ++j) {
        Vec3 turning = Vec3::Zero();
        for (int k = j; k < JOINTS; ++k) {         // everything past this joint hangs on it
            const Vec3 middle = at.p[k + 1] + at.R[k + 1] * arm.balance[k];
            turning += (middle - at.p[j + 1]).cross(Vec3(0, 0, -9.81 * arm.mass[k]));
        }
        out[j] = turning.dot(at.R[j + 1] * arm.axis[j]);
    }
    return out;
}

Log sagged(const Arm& arm, const Convention& rule, const Log& log, double give) {
    Log out = log;
    for (Angles& row : out) {
        const PerJoint pull = load(arm, rule, row);
        for (int j = 0; j < TURNING; ++j) row[j] += give * pull[j] * rule.sign[j];
    }
    return out;
}
