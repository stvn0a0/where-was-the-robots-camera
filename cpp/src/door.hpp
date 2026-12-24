// The one way in and out: a problem as JSON, an answer as JSON. The same checks, in the same order and with the same
// messages, as src/armcam/door.py.
#pragma once

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "problem.hpp"

struct BrokenProblem : std::runtime_error {
    using std::runtime_error::runtime_error;
};

Problem read_problem(const nlohmann::json&);

// The whole way: the answer to a problem, both as text. Throws BrokenProblem when there's nothing to solve.
std::string solved(const std::string& problem);

// Where the arm's points are at every row of the log, for a problem that also has zeros_deg and give. For the tests.
std::string points_of(const std::string& problem);
