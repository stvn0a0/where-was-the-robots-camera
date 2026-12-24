#include "camera.hpp"

#include <algorithm>

constexpr double CLOSEST = .02;      // meters; anything nearer (or behind the camera) is treated as being this far away

Seen see(const Vec3& Y, const Lens& lens) {
    const double z = std::max(Y.z(), CLOSEST), f = lens.focal_px;
    const Vec2 x = Y.head<2>() / z;
    const double r2 = x.squaredNorm(), bend = 1 + lens.k1 * r2;
    Eigen::Matrix<double, 2, 3> x_Y;
    x_Y << 1 / z, 0, -x[0] / z, 0, 1 / z, -x[1] / z;
    const Eigen::Matrix2d d_x = f * (bend * Eigen::Matrix2d::Identity() + 2 * lens.k1 * x * x.transpose());
    return {f * bend * x + Vec2(lens.width, lens.height) / 2, f * bend * x, f * r2 * x, d_x * x_Y};
}
