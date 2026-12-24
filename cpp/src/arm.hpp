// From logged joint angles to 3D points on the arm, and the arm's weight on each joint. The same sums as src/armcam/arm.py.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <map>
#include <string>
#include <vector>

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr int JOINTS = 6;          // the sixth is the gripper, logged as a percentage of its opening
constexpr int TURNING = 5;         // the joints whose log is an angle
constexpr int POINTS = 12;

using Angles = std::array<double, JOINTS>;
using Log = std::vector<Angles>;
using PerJoint = std::array<double, TURNING>;

struct Convention {
    PerJoint sign, zero_deg;
};

struct Arm {
    std::string name;
    std::array<Vec3, JOINTS> position;     // where each link sits on the link before it, meters
    std::array<Mat3, JOINTS> rotation;     // how it is turned there when its joint is at zero
    std::array<Vec3, JOINTS> axis;         // the direction its joint turns around
    std::array<Vec2, JOINTS> range;        // how far the joint can go, radians
    std::array<double, JOINTS> mass;       // of the link after each joint, kilograms
    std::array<Vec3, JOINTS> balance;      // that link's center of mass, on the link
    std::array<int, POINTS> link;          // the link each point sits on, 0 being the base
    std::array<Vec3, POINTS> offset;       // where on that link, meters
    std::map<std::string, Convention> conventions;
};

// The base and the six links after it.
struct Pose {
    std::array<Mat3, JOINTS + 1> R;
    std::array<Vec3, JOINTS + 1> p;
};

double radians(double degrees);
Mat3 turn(const Vec3& axis, double angle);

Angles model_angles(const Arm&, const Convention&, const Angles& log_deg, const PerJoint& zeros_deg);
Pose pose(const Arm&, const Angles& model_angles);
std::array<Vec3, POINTS> points(const Arm&, const Pose&);

// How hard the arm's own weight turns each joint, in newton meters, toward larger model angles.
PerJoint load(const Arm&, const Convention&, const Angles& log_deg);

// The log as the arm really stood, if every joint gives way by `give` degrees per newton meter.
Log sagged(const Arm&, const Convention&, const Log&, double give);
