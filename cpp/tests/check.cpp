// Small checks that need no Python: every slope against a tiny step up and down.
#include <cmath>
#include <cstdio>

#include "model.hpp"

static int wrong = 0;

static void close(const char* what, double got, double wanted, double within) {
    if (std::abs(got - wanted) <= within) return;
    std::printf("%s: got %.9g, wanted %.9g\n", what, got, wanted);
    ++wrong;
}

static void camera_slopes() {
    const Lens lens{520, -.12, 640, 480};
    const double h = 1e-6;
    for (const Vec3& Y : {Vec3(.1, -.2, .7), Vec3(-.4, .05, .5), Vec3(0, 0, 1)}) {
        const Seen at = see(Y, lens);
        const auto slope = [&](const Lens& a, const Lens& b) -> Vec2 { return (see(Y, b).uv - see(Y, a).uv) / (2 * h); };
        Lens up = lens, down = lens;
        up.focal_px *= std::exp(h), down.focal_px *= std::exp(-h);
        const Vec2 focal = slope(down, up);
        up = down = lens;
        up.k1 += h, down.k1 -= h;
        const Vec2 bend = slope(down, up);
        for (int row = 0; row < 2; ++row) {
            close("slope against log focal length", at.by_focal[row], focal[row], 1e-4);
            close("slope against k1", at.by_k1[row], bend[row], 1e-4);
            for (int k = 0; k < 3; ++k) {
                const Vec3 step = h * Vec3::Unit(k);
                close("slope against the place", at.by_Y(row, k), (see(Y + step, lens).uv - see(Y - step, lens).uv)[row] / (2 * h), 1e-4);
            }
        }
    }
}

// A made-up arm whose joints turn around different axes, and a log that moves. All 15 unknowns at once.
static void all_slopes() {
    Problem p{};
    for (int j = 0; j < JOINTS; ++j) {
        p.arm.position[j] = Vec3(.01 * j, -.02, .06 + .01 * j);
        p.arm.rotation[j] = turn(Vec3::Unit((j + 1) % 3), .2 * j);
        p.arm.axis[j] = Vec3::Unit(j % 3);
        p.arm.range[j] = {-1, 1};
        p.arm.mass[j] = .1 + .02 * j;
        p.arm.balance[j] = Vec3(.01, .03, .02 * j);
    }
    for (int k = 0; k < POINTS; ++k) p.arm.link[k] = k % (JOINTS + 1), p.arm.offset[k] = Vec3(.01 * k, .02, -.01);
    p.arm.conventions["made up"] = {{1, -1, 1, 1, -1}, {0, 90, 0, 0, 0}};
    p.convention = "made up", p.fps = 30, p.width = 1280, p.height = 720;
    for (int i = 0; i < 40; ++i) p.log.push_back({2. * i, 90 + 1.5 * i, 3. * i, -1. * i, 4. * i, 50});
    const Scene scene = make_scene(p);
    const Mat3 R0 = turn(Vec3(1, 2, 2) / 3, 2.1);
    Vec15 v;
    v << std::log(500.), -.1, .05, -.08, .03, .02, -.05, .8, 1, -4, 3, 2, -6, .037, 2.5;
    std::array<bool, POINTS> all;
    all.fill(true);
    Places at, up, down;
    Model(scene, v, R0).look(20, all, true, at);
    for (int i = 0; i < UNKNOWNS; ++i) {
        const double h = 1e-6;
        Model(scene, v + h * Vec15::Unit(i), R0).look(20, all, false, up);
        Model(scene, v - h * Vec15::Unit(i), R0).look(20, all, false, down);
        for (int k = 0; k < POINTS; ++k)
            for (int row = 0; row < 2; ++row)
                close(("unknown " + std::to_string(i) + ", point " + std::to_string(k)).c_str(), at.J[k](row, i), (up.uv[k] - down.uv[k])[row] / (2 * h), 1e-3);
    }
}

static void behind_the_camera() {
    const Seen at = see(Vec3(.1, .1, -1), {520, 0, 640, 480});
    close("a point behind the camera stays a number", std::isfinite(at.uv[0]) && std::isfinite(at.by_Y.sum()), 1, 0);
}

int main() {
    camera_slopes();
    all_slopes();
    behind_the_camera();
    std::printf(wrong ? "%d wrong\n" : "all fine\n", wrong);
    return wrong != 0;
}
