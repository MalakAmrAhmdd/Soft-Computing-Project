cmake_minimum_required(VERSION 3.16)
project(SoftProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(soft_project_core STATIC
    src/Activation.cpp
    src/Dataset.cpp
    src/Evaluator.cpp
    src/Layer.cpp
    src/Loss.cpp
    src/ModelIO.cpp
    src/Network.cpp
    src/Scaler.cpp
    src/Trainer.cpp
)
target_include_directories(soft_project_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/inc)

enable_testing()

foreach(test_name
    test_independent
    test_layer_network
    test_scaler_modelio
    test_trainer_evaluator
)
    add_executable(${test_name} ${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE soft_project_core)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
