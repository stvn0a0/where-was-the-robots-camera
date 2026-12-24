// What a solver gets to see.
#pragma once

#include "arm.hpp"

struct Rules {
    double camera_cm, camera_share, frames, points, miss_px;     // when to refuse
    double seen;                                                 // how clearly a point has to be seen to count
    double alike_deg;                                            // how far apart poses can be and still share a mistake
    double widen;                                                // every range is made this much wider
};

struct Frame {
    int row;                                 // which row of the log
    std::array<Vec2, POINTS> xy;             // where the finder saw each point, in the video's own pixels
    std::array<double, POINTS> sigma;        // how far off that typically is
    std::array<bool, POINTS> use;            // false: not seen well enough, its place means nothing
};

struct Problem {
    Arm arm;
    std::string convention;
    double fps;
    double width, height;
    Log log;
    std::vector<Frame> frames;
    Rules rules;
};
