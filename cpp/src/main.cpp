// armcam-solve problem.json > answer.json          "-" reads the problem from standard input
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "door.hpp"

int main(int count, char** words) {
    const bool points = count == 3 && std::string(words[1]) == "--points";       // for the tests
    if (count != 2 && !points) {
        std::cerr << "usage: armcam-solve problem.json > answer.json\n";
        return 2;
    }
    const std::string from = words[count - 1];
    std::ifstream file;
    if (from != "-") {
        file.open(from, std::ios::binary);
        if (!file) {
            std::cerr << "can't open " << from << "\n";
            return 2;
        }
    }
    const std::string text(std::istreambuf_iterator<char>(from == "-" ? std::cin : file), {});
    try {
        std::cout << (points ? points_of(text) : solved(text)) << "\n";
    } catch (const BrokenProblem& broken) {
        std::cout << nlohmann::json{{"error", broken.what()}}.dump() << "\n";
        return 1;
    }
}
