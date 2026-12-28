cmake_minimum_required(VERSION 3.16)
project(minuit2_random_fits LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Minuit2 CONFIG REQUIRED)

add_executable(random_fits main.cpp)
target_link_libraries(random_fits PRIVATE Minuit2::Minuit2)
