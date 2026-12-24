#include "model.hpp"

#include <algorithm>
#include <cmath>

Scene make_scene(const Problem& p) {
    const Convention& rule = p.arm.conventions.at(p.convention);
    Scene s{p.arm, rule, p.log, sagged(p.arm, rule, p.log, 1), p.fps, 640 * p.height / p.width};
    for (size_t i = 0; i < p.log.size(); ++i)
        for (int j = 0; j < JOINTS; ++j) s.pull[i][j] -= p.log[i][j];
    return s;
}

void log_at(const Log& log, double row, Angles& value, Angles& per_row) {
    const double last = double(log.size()) - 1, within = std::clamp(row, 0., last);
    const size_t i = size_t(std::max(0., std::min(std::floor(within), last - 1))), next = std::min(i + 1, log.size() - 1);
    for (int j = 0; j < JOINTS; ++j) {
        const double step = log[next][j] - log[i][j];
        value[j] = log[i][j] + step * (within - double(i));
        per_row[j] = within == row ? step : 0;             // before the first and after the last row nothing moves
    }
}

Mat3 small_turn(const Vec3& w) {
    const double a = w.norm();
    return a > 1e-12 ? turn(w / a, a) : Mat3::Identity();
}

// Column k is the axis around which the camera turns when w[k] grows (the left Jacobian of a rotation).
static Mat3 left_slopes(const Vec3& w) {
    const double a = w.norm();
    Mat3 K;
    K << 0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0;
    if (a < 1e-6) return Mat3::Identity() + K / 2;
    return Mat3::Identity() + (1 - std::cos(a)) / (a * a) * K + (a - std::sin(a)) / (a * a * a) * K * K;
}

Model::Model(const Scene& s, const Vec15& v, const Mat3& R0)
    : scene(s), delay_rows(v[13] * s.fps), give(v[14]), zeros{v[8], v[9], v[10], v[11], v[12]}, lens{std::exp(v[0]), v[1], 640, s.height},
      R(small_turn(v.segment<3>(2)) * R0), spin(left_slopes(v.segment<3>(2))), t(v.segment<3>(5)) {}

void Model::look(int row, const std::array<bool, POINTS>& use, bool slopes, Places& out) const {
    const Arm& arm = scene.arm;
    Angles log, step, pull, pull_step;
    log_at(scene.log, row - delay_rows, log, step);
    log_at(scene.pull, row - delay_rows, pull, pull_step);
    for (int j = 0; j < JOINTS; ++j) log[j] += give * pull[j], step[j] += give * pull_step[j];
    const Pose at = pose(arm, model_angles(arm, scene.rule, log, zeros));

    std::array<Vec3, TURNING> axis;
    for (int j = 0; j < TURNING; ++j) axis[j] = at.R[j + 1] * arm.axis[j];
    for (int k = 0; k < POINTS; ++k) {
        if (!use[k]) continue;
        const int link = arm.link[k];
        const Vec3 X = at.p[link] + at.R[link] * arm.offset[k], RX = R * X;
        const Seen seen = see(RX + t, lens);
        out.uv[k] = seen.uv;
        if (!slopes) continue;
        Slopes& J = out.J[k];
        J.col(0) = seen.by_focal;
        J.col(1) = seen.by_k1;
        for (int i = 0; i < 3; ++i) J.col(2 + i) = seen.by_Y * spin.col(i).cross(RX);
        J.middleCols<3>(5) = seen.by_Y;
        J.rightCols<7>().setZero();
        const Eigen::Matrix<double, 2, 3> by_X = seen.by_Y * R;
        for (int j = 0; j < TURNING && j < link; ++j) {              // a joint only moves what comes after it
            const Vec2 turned = by_X * axis[j].cross(X - at.p[j + 1]) * radians(scene.rule.sign[j]);
            J.col(8 + j) = -turned;
            J.col(13) -= scene.fps * step[j] * turned;
            J.col(14) += pull[j] * turned;
        }
    }
}
