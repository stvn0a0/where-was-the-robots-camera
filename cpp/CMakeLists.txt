# On the computer:   cmake -S cpp -B cpp/build && cmake --build cpp/build --config Release
# In the browser:    cmake -S cpp -B cpp/build-web -G Ninja -DCMAKE_TOOLCHAIN_FILE=<emsdk>/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake
#                    cmake --build cpp/build-web          gives solver.mjs and solver.wasm (Emscripten 7.0.5)
cmake_minimum_required(VERSION 3.24)
project(armcam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")     # the same place for every build type

# Two header-only libraries, pinned. SOURCE_SUBDIR points nowhere so that their own build files stay out of this one.
include(FetchContent)
FetchContent_Declare(eigen SOURCE_SUBDIR none
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.1/eigen-3.4.1.tar.gz
  URL_HASH SHA256=b93c667d1b69265cdb4d9f30ec21f8facbbe8b307cf34c0b9942834c6d4fdbe2)
FetchContent_Declare(json SOURCE_SUBDIR none
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
FetchContent_MakeAvailable(eigen json)

if(EMSCRIPTEN)      # C++ exceptions through JavaScript, so a broken problem gives a message. Before the library, which needs it as well.
  add_compile_options(-fexceptions)
  add_link_options(-fexceptions)
endif()

add_library(armcam STATIC src/arm.cpp src/camera.cpp src/model.cpp src/solve.cpp src/door.cpp)
target_include_directories(armcam PUBLIC src)
target_include_directories(armcam SYSTEM PUBLIC ${eigen_SOURCE_DIR} ${json_SOURCE_DIR}/single_include)
if(MSVC)
  target_compile_options(armcam PUBLIC /W4 /utf-8)
else()
  target_compile_options(armcam PUBLIC -Wall -Wextra)
endif()

if(EMSCRIPTEN)
  add_executable(solver src/web.cpp)
  target_link_libraries(solver armcam)
  set_target_properties(solver PROPERTIES SUFFIX .mjs)
  target_link_options(solver PRIVATE -sMODULARIZE -sEXPORT_ES6 -sALLOW_MEMORY_GROWTH -sSTACK_SIZE=1MB -sFILESYSTEM=0
    -sEXPORTED_FUNCTIONS=_solve,_malloc,_free -sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$stringToNewUTF8,$UTF8ToString --post-js=${CMAKE_CURRENT_SOURCE_DIR}/src/web.js)
  set_target_properties(solver PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/web.js)
  return()
endif()

add_executable(armcam-solve src/main.cpp)
target_link_libraries(armcam-solve armcam)
add_executable(armcam-check tests/check.cpp)
target_link_libraries(armcam-check armcam)
