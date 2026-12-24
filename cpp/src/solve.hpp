// Work out the camera, the joints' zero errors and the video's delay from points found in the video.
// The same steps, in the same order and with the same constants, as src/armcam/solve.py.
#pragma once

#include <map>
#include <optional>

#include "model.hpp"

struct Solution {                             // everything Answer has in solve.py once a camera was found
    double focal_px, k1;
    Mat3 R;
    Vec3 t, camera_arm;
    std::optional<Vec3> camera_base;          // missing when the video doesn't show it well enough
    PerJoint zeros_deg;
    double delay_ms, give;
    std::map<std::string, Vec2> ranges;       // 95% ranges
    Mat3 camera_cov;
    double width_cm, typical_miss_px;
};

struct Answer {
    bool cannot_tell = false;
    std::string reason;
    std::optional<Solution> best;
};

Answer solve(const Problem&);
