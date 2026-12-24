#include "solve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>

namespace {

constexpr int MOVING_TIP = 9;                         // never used; the points before it are the arm without its base
constexpr int PAIRS[][2] = {{0, 1}, {2, 3}, {4, 5}, {10, 11}};      // two sides of the same thing, which the finder may mix up
constexpr double SHORTEST = -.05, LONGEST = .25;      // seconds the video may lag behind the log
constexpr double FAR_OFF = 2;                         // beyond this many typical errors a point counts less and less
constexpr double INSIDE_95 = 7.815;                   // chi-square, three directions
constexpr const char* NAMES[] = {"pan_deg", "lift_deg", "elbow_deg", "wrist_bend_deg", "wrist_roll_deg"};

// What is believed before looking at any video: value and how far off it could be.
const Vec15 BELIEF = (Vec15() << std::log(550.), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .1, 0).finished();
const Vec15 DOUBT = (Vec15() << .7, .1, 100, 100, 100, 100, 100, 100, 5, 10, 10, 10, 10, .09, 5).finished();

struct Row {
    Frame seen;                // in 640-wide pixels
    double share;              // ten frames of the same pose count as one
};
using Rows = std::vector<Row>;

double robust(double far) { return FAR_OFF * FAR_OFF * std::log1p(far / (FAR_OFF * FAR_OFF)); }

std::string whole(double x) {
    char out[32];
    std::snprintf(out, sizeof out, "%.0f", x);
    return out;
}

std::string plain(double x) {
    char out[32];
    std::snprintf(out, sizeof out, "%g", x);
    return out;
}

// ---- least squares

struct Sums {
    double cost = 0;
    Mat15 A = Mat15::Zero();       // the normal equations' matrix and right side
    Vec15 g = Vec15::Zero();
};

using Free = std::vector<int>;     // the unknowns that may move

Sums add_up(const Scene& scene, const Rows& rows, const Vec15& v, const Mat3& R0, double soften, const Free& free, bool slopes) {
    const Model model(scene, v, R0);
    Sums sum;
    Places places;
    for (const Row& row : rows) {
        model.look(row.seen.row, row.seen.use, slopes, places);
        for (int k = 0; k < POINTS; ++k) {
            if (!row.seen.use[k]) continue;
            const double sigma = std::max(row.seen.sigma[k], soften);
            const Vec2 off = places.uv[k] - row.seen.xy[k];
            const double e2 = off.squaredNorm() / (sigma * sigma);
            sum.cost += row.share * robust(e2);
            if (!slopes) continue;
            const double weight = row.share / (sigma * sigma) / (1 + e2 / (FAR_OFF * FAR_OFF));
            const Slopes& J = places.J[k];
            sum.A.noalias() += weight * J.transpose() * J;
            sum.g.noalias() += weight * J.transpose() * off;
        }
    }
    for (int i : free) {
        const double gap = (v[i] - BELIEF[i]) / DOUBT[i];
        sum.cost += gap * gap;
        sum.A(i, i) += 1 / (DOUBT[i] * DOUBT[i]);
        sum.g[i] += gap / DOUBT[i];
    }
    return sum;
}

// Levenberg-Marquardt: jump to where a straight-line model of the misses would be smallest; if that made things worse,
// take a shorter, more careful step.
double fit(const Scene& scene, const Rows& rows, Vec15& v, const Mat3& R0, double soften, const Free& free, int rounds) {
    double careful = 1e-3;
    Sums now = add_up(scene, rows, v, R0, soften, free, true);
    for (int round = 0; round < rounds; ++round) {
        Eigen::MatrixXd A = now.A(free, free);
        A.diagonal() *= 1 + careful;
        const Eigen::VectorXd step = A.ldlt().solve(Eigen::VectorXd(-now.g(free)));
        Vec15 next = v;
        for (size_t i = 0; i < free.size(); ++i) next[free[i]] += step[Eigen::Index(i)];
        next[1] = std::clamp(next[1], -.5, .5);
        next[13] = std::clamp(next[13], SHORTEST, LONGEST);
        const double trial = add_up(scene, rows, next, R0, soften, free, false).cost;
        if (trial < now.cost) {
            const bool small = now.cost - trial < 1e-7 * now.cost;
            v = next;
            careful = std::max(careful / 5, 1e-9);
            if (small) break;
            now = add_up(scene, rows, v, R0, soften, free, true);
        } else {
            careful *= 6;
            if (careful > 1e6) break;
        }
    }
    return std::isnan(now.cost) ? HUGE_VAL : now.cost;       // sorting needs a number
}

// Let every joint in every frame take whichever order of near and far face fits better. Returns whether any changed.
bool untangle(const Scene& scene, Rows& rows, const Vec15& v, const Mat3& R0, double soften) {
    const Model model(scene, v, R0);
    std::array<bool, POINTS> all;
    all.fill(true);
    Places places;
    bool changed = false;
    for (Row& row : rows) {
        Frame& f = row.seen;
        model.look(f.row, all, false, places);
        const auto cost = [&](int drawn, int found) {
            if (!f.use[found]) return 0.;
            const double sigma = std::max(f.sigma[found], soften);
            return std::log1p((places.uv[drawn] - f.xy[found]).squaredNorm() / (sigma * sigma) / (FAR_OFF * FAR_OFF));
        };
        for (const auto& [a, b] : PAIRS) {
            if (cost(a, b) + cost(b, a) >= cost(a, a) + cost(b, b) - 1e-9) continue;
            std::swap(f.xy[a], f.xy[b]);
            std::swap(f.sigma[a], f.sigma[b]);
            std::swap(f.use[a], f.use[b]);
            changed = true;
        }
    }
    return changed;
}

// ---- where to start

double median(std::vector<double> x) {
    const size_t half = x.size() / 2;
    std::nth_element(x.begin(), x.begin() + half, x.end());
    if (x.size() % 2) return x[half];
    return (x[half] + *std::max_element(x.begin(), x.begin() + half)) / 2;
}

struct Try {
    double cost;
    Vec15 v;
    Mat3 R0;
};

// Cameras all around the arm, aimed at it, each as far away as makes the arm the size it has in the picture.
std::vector<Try> starts(const Scene& scene, const Rows& rows) {
    std::vector<Vec3> X;
    std::vector<double> us, vs;
    for (const Row& row : rows) {
        Angles log, step;
        log_at(scene.log, row.seen.row, log, step);
        const auto places = points(scene.arm, pose(scene.arm, model_angles(scene.arm, scene.rule, log, {})));
        for (int k = 0; k < MOVING_TIP; ++k) {
            if (!row.seen.use[k]) continue;
            X.push_back(places[k]);
            us.push_back(row.seen.xy[k][0]), vs.push_back(row.seen.xy[k][1]);
        }
    }
    const double count = double(X.size());
    Vec3 middle = Vec3::Zero();
    for (const Vec3& x : X) middle += x / count;
    const Vec2 center = us.empty() ? Vec2(320, scene.height / 2) : Vec2(median(us), median(vs));
    double spread = 0, wide = 0;
    for (size_t i = 0; i < X.size(); ++i) {
        spread += (X[i] - middle).squaredNorm() / count;
        wide += std::min((Vec2(us[i], vs[i]) - center).squaredNorm(), 250. * 250) / count;
    }
    const double far = std::clamp(550 * std::sqrt(spread) * .82 / std::max(std::sqrt(wide), 10.), .15, 3.);
    const Vec2 from_middle = (center - Vec2(320, scene.height / 2)) / 550;
    const Vec3 aim = Vec3(from_middle[0], from_middle[1], 1) * far;
    std::vector<Try> out;
    for (double up : {radians(8), radians(32), radians(62)}) {
        for (int k = 0; k < 8; ++k) {
            const double around = k * 2 * std::numbers::pi / 8;
            const Vec3 z = -Vec3(std::cos(up) * std::cos(around), std::cos(up) * std::sin(around), std::sin(up));
            const Vec3 x = z.cross(Vec3::UnitZ()).normalized();
            Try start{0, BELIEF, {}};
            start.R0.row(0) = x;
            start.R0.row(1) = z.cross(x);
            start.R0.row(2) = z;
            start.v.segment<3>(5) = aim - start.R0 * middle;
            out.push_back(start);
        }
    }
    return out;
}

// ---- the answer

// How much of the finder's mistake two frames share, from 1 (same pose) down to 0 (nothing in common), for some of the
// frames against all. The whole table for a long recording wouldn't fit in a browser's memory.
Eigen::MatrixXd alike(const Eigen::Matrix<double, Eigen::Dynamic, TURNING>& poses, Eigen::Index first, Eigen::Index count, double degrees) {
    Eigen::MatrixXd same(count, poses.rows());
    for (Eigen::Index m = 0; m < poses.rows(); ++m)
        same.col(m) = (-(poses.middleRows(first, count).rowwise() - poses.row(m)).rowwise().squaredNorm().array() / (2 * degrees * degrees)).exp();
    return same;
}

constexpr Eigen::Index AT_ONCE = 64;

struct Camera {
    Vec3 base, by_log;       // relative to the physical base, and to the base direction the log claims
};

Camera camera_places(const Scene& scene, const Vec15& v, const Mat3& R0) {
    const Vec3 base = -(small_turn(v.segment<3>(2)) * R0).transpose() * v.segment<3>(5);
    const Vec3 axis = scene.arm.rotation[0] * scene.arm.axis[0], at = scene.arm.position[0];
    return {base, at + turn(axis, radians(scene.rule.sign[0] * v[8])) * (base - at)};
}

double reach_cm(const Mat3& cov) { return std::sqrt(INSIDE_95 * Eigen::SelfAdjointEigenSolver<Mat3>(cov, Eigen::EigenvaluesOnly).eigenvalues()[2]) * 100; }

Answer describe(const Problem& p, const Scene& scene, const Rows& rows, const Vec15& v, const Mat3& R0,
                const Eigen::Matrix<double, Eigen::Dynamic, TURNING>& poses) {
    const Model model(scene, v, R0);
    const Eigen::Index n = Eigen::Index(rows.size());
    Free all(UNKNOWNS);
    for (int i = 0; i < UNKNOWNS; ++i) all[i] = i;
    const Mat15 A = add_up(scene, rows, v, R0, 1, all, true).A;

    // How far could the finder's mistakes have pushed the answer, if frames of similar poses share them?
    Eigen::MatrixXd pull = Eigen::MatrixXd::Zero(n, 2 * POINTS * UNKNOWNS);
    std::vector<double> misses;
    double calm_sum = 0, calm_e2 = 0, shares = 0;
    Places places;
    for (Eigen::Index i = 0; i < n; ++i) {
        const Row& row = rows[size_t(i)];
        shares += row.share;
        model.look(row.seen.row, row.seen.use, true, places);
        for (int k = 0; k < POINTS; ++k) {
            if (!row.seen.use[k]) continue;
            const double miss = (places.uv[k] - row.seen.xy[k]).norm(), sigma = std::max(row.seen.sigma[k], 1.), e2 = miss * miss / (sigma * sigma);
            const double calm = row.share / (1 + e2 / (FAR_OFF * FAR_OFF));
            misses.push_back(miss);
            calm_sum += calm, calm_e2 += calm * e2;
            for (int axis = 0; axis < 2; ++axis) pull.block<1, UNKNOWNS>(i, (2 * k + axis) * UNKNOWNS) = places.J[k].row(axis) * (calm / sigma);
        }
    }
    Mat15 pushed = Mat15::Zero();
    for (Eigen::Index first = 0; first < n; first += AT_ONCE) {
        const Eigen::Index count = std::min(AT_ONCE, n - first);
        const Eigen::MatrixXd shared = alike(poses, first, count, p.rules.alike_deg) * pull;
        for (int k = 0; k < 2 * POINTS; ++k)
            pushed.noalias() += pull.block(first, k * UNKNOWNS, count, UNKNOWNS).transpose() * shared.middleCols(k * UNKNOWNS, UNKNOWNS);
    }
    // If the points miss by more than the finder promised, widen everything by that much.
    const double worse = std::max(1., calm_e2 / std::max(2 * calm_sum - UNKNOWNS, calm_sum / 2));
    const Mat15 inverse = A.ldlt().solve(Mat15::Identity());
    pushed += DOUBT.cwiseAbs2().cwiseInverse().asDiagonal();
    const Mat15 cov = inverse * pushed * inverse * worse * p.rules.widen * p.rules.widen;

    const Vec15 tiny = (Vec15() << 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-4, 1e-3).finished();
    Eigen::Matrix<double, 3, UNKNOWNS> by_base, by_log;
    for (int i = 0; i < UNKNOWNS; ++i) {
        const Vec15 step = tiny[i] * Vec15::Unit(i);
        const Camera up = camera_places(scene, v + step, R0), down = camera_places(scene, v - step, R0);
        by_base.col(i) = (up.base - down.base) / (2 * tiny[i]);
        by_log.col(i) = (up.by_log - down.by_log) / (2 * tiny[i]);
    }
    const Camera camera = camera_places(scene, v, R0);
    const double allowed = std::max(p.rules.camera_cm, p.rules.camera_share * camera.by_log.norm() * 100), unit = p.width / 640;
    const Vec15 sd = 1.96 * cov.diagonal().cwiseSqrt();

    Solution s;
    s.focal_px = std::exp(v[0]) * unit, s.k1 = v[1];
    s.R = small_turn(v.segment<3>(2)) * R0, s.t = v.segment<3>(5);
    s.camera_arm = camera.by_log, s.camera_cov = by_log * cov * by_log.transpose();
    if (reach_cm(by_base * cov * by_base.transpose()) <= allowed) s.camera_base = camera.base;
    s.delay_ms = 1000 * v[13], s.give = v[14];
    s.width_cm = reach_cm(s.camera_cov), s.typical_miss_px = median(misses);
    const auto range = [&](int i, double scale) { return Vec2((v[i] - sd[i]) * scale, (v[i] + sd[i]) * scale); };
    s.ranges = {{"focal_px", Vec2(std::exp(v[0] - sd[0]) * unit, std::exp(v[0] + sd[0]) * unit)}, {"k1", range(1, 1)}, {"delay_ms", range(13, 1000)}, {"give", range(14, 1)}};
    for (int j = 0; j < TURNING; ++j) s.zeros_deg[j] = v[8 + j], s.ranges[NAMES[j]] = range(8 + j, 1);

    Answer a{false, "", s};
    if (s.typical_miss_px > p.rules.miss_px) {
        a.cannot_tell = true;
        a.reason = "the points don't match this arm: even the best camera typically misses them by " + whole(s.typical_miss_px)
                 + " px. It may be another arm, a moved camera, or angles in other units";
    } else if (s.width_cm > allowed) {
        a.cannot_tell = true;
        a.reason = std::string(shares < 2 ? "the arm barely moves" : "a near, wide lens and a far, narrow one fit this video about equally well")
                 + ", so the camera could be " + whole(s.width_cm) + " cm away from the best guess";
    }
    return a;
}

}  // namespace

Answer solve(const Problem& p) {
    const Scene scene = make_scene(p);
    const double unit = 640 / p.width;
    Rows rows;
    for (Frame f : p.frames) {
        if (double(std::count(f.use.begin(), f.use.end(), true)) < p.rules.points) continue;
        for (int k = 0; k < POINTS; ++k) f.xy[k] *= unit, f.sigma[k] = std::max(f.sigma[k] * unit, 1.);
        rows.push_back({f, 1});
    }
    if (double(rows.size()) < p.rules.frames) {
        return {true, "too little of the arm is visible: " + std::to_string(rows.size()) + " frames show " + plain(p.rules.points) + " or more points, and "
                + plain(p.rules.frames) + " are needed", {}};
    }

    Rows few;                                             // 40 frames spread over the recording are enough to find the right valley
    const double stride = double(rows.size() - 1) / 39;
    for (int i = 0, last = -1; i < 40; ++i) {
        const int at = i == 39 ? int(rows.size()) - 1 : int(i * stride);
        if (at != last) few.push_back(rows[size_t(at)]);
        last = at;
    }
    const Eigen::Index n = Eigen::Index(rows.size());
    Eigen::Matrix<double, Eigen::Dynamic, TURNING> poses(n, TURNING);
    for (Eigen::Index i = 0; i < n; ++i)
        for (int j = 0; j < TURNING; ++j) poses(i, j) = p.log[size_t(rows[size_t(i)].seen.row)][j];
    for (Eigen::Index first = 0; first < n; first += AT_ONCE) {
        const Eigen::VectorXd sum = alike(poses, first, std::min(AT_ONCE, n - first), p.rules.alike_deg).rowwise().sum();
        for (Eigen::Index i = 0; i < sum.size(); ++i) rows[size_t(first + i)].share = 1 / sum[i];
    }

    const Free camera_only = {0, 2, 3, 4, 5, 6, 7};
    Free everything(UNKNOWNS);
    for (int i = 0; i < UNKNOWNS; ++i) everything[i] = i;
    std::vector<Try> tries = starts(scene, few);
    for (Try& t : tries) {
        fit(scene, few, t.v, t.R0, 40, camera_only, 12);
        t.cost = fit(scene, few, t.v, t.R0, 12, camera_only, 8);
    }
    std::stable_sort(tries.begin(), tries.end(), [](const Try& a, const Try& b) { return a.cost < b.cost; });
    tries.resize(3);

    const Try* best = nullptr;
    Rows best_rows;
    for (Try& t : tries) {
        Rows mine = rows;                                 // its own copy, as faces get untangled in place
        for (double soften : {10, 4, 1, 1, 1, 1}) {
            fit(scene, mine, t.v, t.R0, soften, everything, 15);
            if (!untangle(scene, mine, t.v, t.R0, soften) && soften == 1) break;
        }
        t.cost = fit(scene, mine, t.v, t.R0, 1, everything, 30);
        if (!best || t.cost < best->cost) best = &t, best_rows = std::move(mine);
    }
    return describe(p, scene, best_rows, best->v, best->R0, poses);
}
