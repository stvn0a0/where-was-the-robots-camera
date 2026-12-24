// The solver for a web page: solve(problem) gives the answer, or {"error": …}, both as JSON text.
#include <emscripten.h>

#include "door.hpp"

extern "C" EMSCRIPTEN_KEEPALIVE const char* solve(const char* problem) {
    static std::string answer;                        // stays put until the next call, so that the page can read it
    try {
        answer = solved(problem);
    } catch (const BrokenProblem& broken) {
        answer = nlohmann::json{{"error", broken.what()}}.dump();
    }
    return answer.c_str();
}
