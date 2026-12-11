cmake_minimum_required(VERSION 3.24)
project(floodwatch_edge LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)

# Python + nanobind discovery (prefer active .venv)
if(NOT DEFINED Python_EXECUTABLE AND EXISTS "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
  set(Python_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
elseif(NOT DEFINED Python_EXECUTABLE AND EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python")
  set(Python_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/bin/python")
endif()

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NB_DIR
  RESULT_VARIABLE NB_RES
)
if(NOT NB_RES EQUAL 0)
  message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}. Install with: uv pip install nanobind")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# TensorRT 10.16 headers (vendored Apache-2.0 official NVIDIA/TensorRT release/10.16 headers)
set(TENSORRT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/engine/third_party/tensorrt/include")
set(STB_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/engine/third_party/stb")

# Core static library: DeviceArena + CUDA kernels + TensorRT backend + FloodEngine + C ABI
set(FW_CORE_SOURCES
  engine/runtime/device_arena.cpp
  engine/runtime/c_api.cpp
)

# Optional kernel & backend sources added incrementally across Phase 4.2-4.4
set(FW_OPTIONAL_SOURCES
  engine/kernels/cuda/depth_fusion.cu
  engine/kernels/cuda/quality_gate.cu
  engine/kernels/cuda/preprocess.cu
  engine/kernels/cuda/water_post.cu
  engine/kernels/cuda/yolo_decode_nms.cu
  engine/kernels/cuda/roi_rgbm_geom.cu
  engine/backends/trt_backend.cpp
  engine/runtime/flood_engine.cpp
)
foreach(_src ${FW_OPTIONAL_SOURCES})
  if(EXISTS "${CMAKE_SOURCE_DIR}/${_src}")
    list(APPEND FW_CORE_SOURCES "${_src}")
  endif()
endforeach()

add_library(floodwatch_core STATIC ${FW_CORE_SOURCES})
set_target_properties(floodwatch_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(floodwatch_core PUBLIC
  "${CMAKE_SOURCE_DIR}/engine/include"
  "${TENSORRT_INCLUDE_DIR}"
  "${STB_INCLUDE_DIR}"
)
target_link_libraries(floodwatch_core PUBLIC CUDA::cudart_static)

if(MSVC)
  target_compile_definitions(floodwatch_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
  target_compile_options(floodwatch_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/O2 /W3 /EHsc /bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=/EHsc,/W3>
  )
else()
  target_compile_options(floodwatch_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
  )
endif()

# nanobind Python module _floodwatch_engine
nanobind_add_module(_floodwatch_engine STABLE_ABI
  engine/bindings/py_module.cpp
)
target_link_libraries(_floodwatch_engine PRIVATE floodwatch_core)

# Install / copy _floodwatch_engine directly into .venv site-packages on build so `import _floodwatch_engine` works immediately
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_path('purelib'))"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE PY_SITE_PACKAGES
)
if(EXISTS "${PY_SITE_PACKAGES}")
  add_custom_command(TARGET _floodwatch_engine POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:_floodwatch_engine>"
      "${PY_SITE_PACKAGES}/$<TARGET_FILE_NAME:_floodwatch_engine>"
    COMMENT "Copying _floodwatch_engine extension into ${PY_SITE_PACKAGES}"
  )
endif()

# Standalone C++ apps (enabled once source files exist in Phase 4.4)
if(EXISTS "${CMAKE_SOURCE_DIR}/engine/apps/bench_kernels.cpp")
  add_executable(bench_kernels engine/apps/bench_kernels.cpp)
  target_link_libraries(bench_kernels PRIVATE floodwatch_core)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/engine/apps/floodwatch_edge.cpp")
  add_executable(floodwatch_edge engine/apps/floodwatch_edge.cpp)
  target_link_libraries(floodwatch_edge PRIVATE floodwatch_core)
endif()
