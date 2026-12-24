// Where the arm's points should appear for a given camera, and how those places move when one of the 15 unknowns changes.
//
// 0 log focal length, 1 k1, 2-4 small turn of the camera, 5-7 its shift, 8-12 zero errors (degrees), 13 delay (seconds),
// 14 how much the joints give way under the arm's weight (degrees per newton meter).
#pragma once

#include "camera.hpp"
#include "problem.hpp"

constexpr int UNKNOWNS = 15;
using Vec15 = Eigen::Matrix<double, UNKNOWNS, 1>;
using Mat15 = Eigen::Matrix<double, UNKNOWNS, UNKNOWNS>;
using Slopes = Eigen::Matrix<double, 2, UNKNOWNS>;

// What stays the same during a solve. Pictures are 640 wide from here on.
struct Scene {
    const Arm& arm;
    const Convention& rule;
    const Log& log;
    Log pull;                  // the arm's weight on each joint at every row, in the log's directions
    double fps, height;
};

struct Places {
    std::array<Vec2, POINTS> uv;
    std::array<Slopes, POINTS> J;      // only filled when asked for
};

Scene make_scene(const Problem&);

// The log at a fractional row, and how fast it changes per row.
void log_at(const Log&, double row, Angles& value, Angles& per_row);

Mat3 small_turn(const Vec3& w);

class Model {
public:
    Model(const Scene&, const Vec15& v, const Mat3& R0);
    void look(int row, const std::array<bool, POINTS>& use, bool slopes, Places& out) const;

private:
    const Scene& scene;
    double delay_rows, give;
    PerJoint zeros;
    Lens lens;
    Mat3 R, spin;
    Vec3 t;
};
