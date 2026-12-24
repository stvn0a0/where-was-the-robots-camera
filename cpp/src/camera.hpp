// The camera: from a 3D point to a pixel, and how the pixel moves when something changes a little.
#pragma once

#include "arm.hpp"

struct Lens {
    double focal_px;
    double k1;                 // bends straight lines: below 0 the corners are pulled in, as in most webcams
    double width, height;      // the lens is taken to sit over the picture's middle
};

struct Seen {
    Vec2 uv, by_focal, by_k1;             // the pixel, and its slopes against log focal length and k1
    Eigen::Matrix<double, 2, 3> by_Y;     // and against the place
};

// Y is in the camera's own axes: x right, y down, z ahead.
Seen see(const Vec3& Y, const Lens&);
