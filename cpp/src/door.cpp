#include "door.hpp"

#include <algorithm>
#include <cmath>

#include "solve.hpp"

using nlohmann::json;

namespace {

constexpr int MOVING_TIP = 9;       // the gripper's log isn't an angle that can be trusted
constexpr double FARTHEST = 1e6;    // pixels; squares of much larger numbers don't fit into a number any more

void need(bool fine, const std::string& otherwise) {
    if (!fine) throw BrokenProblem(otherwise);
}

bool number(const json& x) { return x.is_number() && std::isfinite(x.get<double>()); }

bool numbers(const json& x, size_t count) { return x.is_array() && x.size() == count && std::all_of(x.begin(), x.end(), number); }

double rule(const json& problem, const char* part, const char* name) {
    const json &rules = problem["rules"], *of = rules.is_object() && rules.contains(part) ? &rules[part] : nullptr;
    need(of && of->is_object() && of->contains(name) && number((*of)[name]), std::string("rules.") + part + "." + name + " is missing");
    return (*of)[name].get<double>();
}

template <int N>
auto vector(const json& x) {
    if (!numbers(x, N)) throw std::invalid_argument("");
    Eigen::Matrix<double, N, 1> v;
    for (int i = 0; i < N; ++i) v[i] = x[i].get<double>();
    return v;
}

PerJoint per_joint(const json& x) {
    const auto v = vector<TURNING>(x);
    return {v[0], v[1], v[2], v[3], v[4]};
}

double finite(const json& x) {
    if (!number(x)) throw std::invalid_argument("");
    return x.get<double>();
}

Arm read_arm(const json& a) {
    try {
        Arm arm;
        arm.name = a.at("name").get<std::string>();
        const json &joints = a.at("joints"), &points = a.at("points");
        if (joints.size() != JOINTS || points.size() != POINTS) throw std::invalid_argument("");
        for (int j = 0; j < JOINTS; ++j) {
            const json& joint = joints.at(j);
            arm.position[j] = vector<3>(joint.at("position"));
            arm.axis[j] = vector<3>(joint.at("axis"));
            arm.balance[j] = vector<3>(joint.at("balance"));
            arm.mass[j] = finite(joint.at("mass"));
            const auto range = vector<2>(joint.at("range_deg"));
            arm.range[j] = {radians(range[0]), radians(range[1])};
            const json& rows = joint.at("rotation");
            if (rows.size() != 3) throw std::invalid_argument("");
            for (int r = 0; r < 3; ++r) arm.rotation[j].row(r) = vector<3>(rows.at(r));
        }
        for (int k = 0; k < POINTS; ++k) {
            const json& link = points.at(k).at("link");
            if (!link.is_number_integer() || link.get<double>() < 0 || link.get<double>() > JOINTS) throw std::invalid_argument("");
            arm.link[k] = link.get<int>();
            arm.offset[k] = vector<3>(points.at(k).at("offset"));
        }
        for (const auto& [name, c] : a.at("conventions").items()) arm.conventions[name] = {per_joint(c.at("sign")), per_joint(c.at("zero_deg"))};
        return arm;
    } catch (const json::exception&) {
    } catch (const std::invalid_argument&) {
    }
    throw BrokenProblem("the arm's description is incomplete");
}

json parse(const std::string& text) { return json::parse(text, nullptr, false); }

json plain(const Eigen::MatrixXd& m) {
    json rows = json::array();
    for (const auto& row : m.rowwise()) rows.push_back(std::vector<double>(row.begin(), row.end()));
    return m.cols() == 1 ? json(std::vector<double>(m.data(), m.data() + m.size())) : rows;
}

}  // namespace

Problem read_problem(const json& p) {
    need(p.is_object(), "a problem has to be a JSON object");
    for (const char* key : {"arm", "convention", "fps", "size", "log", "frames", "xy", "sigma", "seen", "rules"})
        need(p.contains(key), std::string(key) + " is missing");
    Problem out;
    out.rules = {rule(p, "refuse", "camera_cm"), rule(p, "refuse", "camera_share"), rule(p, "refuse", "frames"), rule(p, "refuse", "points"),
                 rule(p, "refuse", "miss_px"), rule(p, "use", "seen"), rule(p, "ranges", "alike_deg"), rule(p, "ranges", "widen")};
    need(out.rules.alike_deg > 0, "rules.ranges.alike_deg has to be a number above 0");      // with 0 the ranges would come out as nothing at all, or not as numbers
    need(out.rules.widen > 0, "rules.ranges.widen has to be a number above 0");
    need(number(p["fps"]) && p["fps"].get<double>() > 0, "fps has to be a number above 0");
    out.fps = p["fps"].get<double>();
    need(numbers(p["size"], 2) && p["size"][0].get<double>() > 0 && p["size"][1].get<double>() > 0, "size has to be two numbers above 0");
    out.width = p["size"][0].get<double>(), out.height = p["size"][1].get<double>();

    const json &log = p["log"], &frames = p["frames"];
    need(log.is_array() && !log.empty(), "the joint log is empty");
    for (size_t i = 0; i < log.size(); ++i) {
        need(numbers(log[i], JOINTS), "the joint log, row " + std::to_string(i) + ": six numbers are needed");
        out.log.push_back(log[i].get<Angles>());
    }
    need(frames.is_array() && std::all_of(frames.begin(), frames.end(), [](const json& f) { return f.is_number_integer(); }),
         "frames has to hold whole numbers");
    for (const json& f : frames) {
        need(f.get<double>() >= 0 && f.get<double>() < double(log.size()),
             "frame " + f.dump() + " is outside the joint log, which has " + std::to_string(log.size()) + " rows");
    }
    for (const char* key : {"xy", "sigma", "seen"}) {
        need(p[key].is_array() && p[key].size() == frames.size(), std::string(key) + " needs as many rows as frames");
        for (size_t i = 0; i < frames.size(); ++i)
            need(p[key][i].is_array() && p[key][i].size() == POINTS, "frame " + frames[i].dump() + ": " + key + " needs 12 entries");
    }
    for (size_t i = 0; i < frames.size(); ++i) {
        Frame f{frames[i].get<int>(), {}, {}, {}};
        for (int k = 0; k < POINTS; ++k) {
            const std::string where = "frame " + frames[i].dump() + ", point " + std::to_string(k) + ": ";
            const json &xy = p["xy"][i][k], &sigma = p["sigma"][i][k], &seen = p["seen"][i][k];
            need(number(seen), where + "seen isn't a number");
            f.use[k] = seen.get<double>() > out.rules.seen && k != MOVING_TIP;
            if (f.use[k]) need(numbers(xy, 2) && number(sigma), where + "it counts as seen, but its place or sigma isn't a number");
            if (f.use[k]) need(std::max(std::abs(xy[0].get<double>()), std::abs(xy[1].get<double>())) <= FARTHEST, where + "its place is more than a million pixels away");
            f.xy[k] = f.use[k] ? Vec2(xy[0].get<double>(), xy[1].get<double>()) : Vec2(0, 0);      // an unseen point may hold anything
            f.sigma[k] = f.use[k] ? sigma.get<double>() : 1;
        }
        out.frames.push_back(f);
    }
    out.arm = read_arm(p["arm"]);
    const std::string convention = p["convention"].is_string() ? p["convention"].get<std::string>() : p["convention"].dump();
    need(out.arm.conventions.contains(convention), out.arm.name + " has no zero convention called '" + convention + "'");
    out.convention = convention;
    return out;
}

std::string solved(const std::string& problem) {
    const Problem p = read_problem(parse(problem));
    const Answer a = solve(p);
    json out = {{"status", a.cannot_tell ? "cannot tell" : "answer"}, {"reason", a.reason}, {"convention", p.convention}, {"give", 0.}};
    for (const char* key : {"lens", "focal_px", "R", "t", "camera_arm", "camera_base", "zeros_deg", "delay_ms", "ranges", "camera_cov", "width_cm", "typical_miss_px"})
        out[key] = nullptr;
    if (a.best) {
        const Solution& s = *a.best;
        out["lens"] = {{"focal_px", s.focal_px}, {"k1", s.k1}, {"size", {p.width, p.height}}};
        out["focal_px"] = s.focal_px, out["delay_ms"] = s.delay_ms, out["give"] = s.give;
        out["R"] = plain(s.R), out["t"] = plain(s.t), out["camera_arm"] = plain(s.camera_arm), out["camera_cov"] = plain(s.camera_cov);
        if (s.camera_base) out["camera_base"] = plain(*s.camera_base);
        out["zeros_deg"] = s.zeros_deg, out["width_cm"] = s.width_cm, out["typical_miss_px"] = s.typical_miss_px;
        for (const auto& [name, range] : s.ranges) out["ranges"][name] = {range[0], range[1]};
    }
    return out.dump();
}

std::string points_of(const std::string& problem) {
    const json given = parse(problem);
    const Problem p = read_problem(given);
    const Convention& rule = p.arm.conventions.at(p.convention);
    json rows = json::array();
    for (const Angles& row : sagged(p.arm, rule, p.log, given.at("give").get<double>())) {
        json places = json::array();
        for (const Vec3& X : points(p.arm, pose(p.arm, model_angles(p.arm, rule, row, per_joint(given.at("zeros_deg")))))) places.push_back({X[0], X[1], X[2]});
        rows.push_back(places);
    }
    return json{{"points", rows}}.dump();
}
