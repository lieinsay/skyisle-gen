# 空岛行星生成器的 C++ 核心库（docs/PLAN-CORE.md）：不含 Python、不含 Godot。
#   静态库 skyisle_core ——游戏（Zhouzhu）以子模块只编它；
#   Python 扩展 _core   —— SKYISLE_PYTHON=ON 且找得到 nanobind 时（输出到 ../skyisle_gen/）；
#   自检 core_selftest   —— ctest。
# 一键构建：python core/build.py（Windows 自动进 VS 的 x64 环境）。
cmake_minimum_required(VERSION 3.20)
project(skyisle_core LANGUAGES CXX)

option(SKYISLE_PYTHON "构建 Python 扩展 _core（nanobind）" ON)
option(SKYISLE_TESTS "构建 C++ 自检 core_selftest" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(skyisle_core STATIC
  src/rng.cpp
  src/grid.cpp
  src/flow.cpp
  src/config.cpp
  src/island/layout.cpp
  src/island/territory.cpp
  src/island/terrain.cpp
  src/island/strat.cpp
  src/island/landforms.cpp
  src/island/coast.cpp
  src/island/groundwater.cpp
  src/island/river.cpp
  src/island/channel_evolution.cpp
  src/island/bedrock_processes.cpp
    src/island/lake_storage.cpp
    src/island/structural_basins.cpp
    src/island/watershed_season.cpp
    src/island/channel_shape.cpp
    src/island/watershed_geometry.cpp
    src/island/local_watershed.cpp
    src/island/hillslope_creep.cpp
    src/island/lake_shore.cpp
    src/island/shore_recharge.cpp
    src/island/local_passages.cpp
    src/island/local_runout.cpp
    src/island/local_bedload.cpp
    src/island/accepted_bedload.cpp
    src/island/reach_landform.cpp
    src/island/reach_gravel_routing.cpp
    src/island/reach_lateral_load.cpp
    src/island/reach_repose.cpp
    src/island/reach_drainage.cpp
    src/island/colluvial_storm.cpp
    src/island/lateral_erosion.cpp
    src/island/local_rock_detail.cpp
    src/island/watershed_formation.cpp
    src/island/watershed_direct.cpp
    src/island/watershed_detail.cpp
    src/island/contact_solution.cpp
    src/island/local_water.cpp
    src/island/local_lakes.cpp
    src/island/local_channels.cpp
    src/island/local_catchments.cpp
    src/island/local_flow_surface.cpp
    src/island/local_terrain_appearance.cpp
    src/island/local_coarsen_water.cpp
    src/island/local_terrain_projection.cpp
    src/island/terrain_study.cpp
    src/island/bank_curve.cpp
    src/island/bank_curve_bed.cpp
    src/island/bank_curve_rock.cpp
    src/island/bank_ribbon.cpp
    src/island/bank_curve_hydraulics.cpp
    src/island/island_body_3d.cpp
    src/island/hydro_archive.cpp
    src/island/hydro_input.cpp
    src/island/island_body_lake.cpp
    src/island/island_body_mesh.cpp
    src/island/island_body_survey.cpp
    src/island/island_body_views.cpp
    src/island/local_facet_flow.cpp
    src/island/inlet_delta.cpp
  src/island/rivernet.cpp
  src/island/hydro.cpp
  src/island/lakes.cpp
  src/island/rivercurve.cpp
  src/island/surface.cpp
  src/island/farmland.cpp
  src/island/waterworks.cpp
  src/island/market.cpp
  src/island/build.cpp
  src/island/resources.cpp
  src/island/climate.cpp
  src/island/settle.cpp
  src/island/generate.cpp
  src/planet/sphere.cpp
  src/planet/stage12.cpp
  src/planet/stage3.cpp
  src/planet/stage4.cpp
  src/planet/view.cpp
  src/planet/graph.cpp
  src/planet/stage5.cpp
  src/planet/stage6.cpp
  src/planet/stage7.cpp
  src/planet/stage8.cpp
  src/planet/stage9.cpp
  src/town/geom.cpp
  src/town/raster.cpp
  src/town/site.cpp
  src/town/site_window.cpp
  src/town/site_synth.cpp
  src/town/style.cpp
  src/town/analysis.cpp
  src/town/orient.cpp
  src/town/network.cpp
  src/town/plan.cpp
  src/town/op_fishbone.cpp
  src/town/op_organic.cpp
  src/town/functions.cpp
  src/town/compound.cpp
  src/town/verify.cpp
  src/town/contour.cpp
  src/town/op_common.cpp
  src/town/op_street.cpp
  src/town/op_waterfront.cpp
  src/town/op_dispersed.cpp
  src/town/op_green.cpp
  src/town/op_comb.cpp
  src/town/op_contour.cpp
  src/town/op_enclosure.cpp
)
target_include_directories(skyisle_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(skyisle_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
# 第三方：pocketfft（与 numpy 2.x 的 np.fft 同一份实现，BSD 3-Clause；numpy v2.5.2 引用的提交 33ae5dc）
target_include_directories(skyisle_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_include_directories(skyisle_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen-3.4.0)
find_package(Threads REQUIRED)
target_link_libraries(skyisle_core PUBLIC Threads::Threads)
if(MSVC)
  # 默认 /fp:precise、不开 /arch:AVX2：乘加不合并成 FMA，浮点次序尽量与 numpy 同
  target_compile_options(skyisle_core PUBLIC /utf-8 /EHsc /permissive- /W3 /wd4244 /wd4267)
else()
  target_compile_options(skyisle_core PUBLIC -ffp-contract=off -Wall -Wno-sign-compare)
endif()

if(SKYISLE_TESTS)
  enable_testing()
  add_executable(core_selftest tests/selftest.cpp)
  target_link_libraries(core_selftest PRIVATE skyisle_core)
  add_test(NAME core_selftest COMMAND core_selftest)
endif()

if(SKYISLE_PYTHON)
  find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT nanobind_DIR)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_DIR)
  endif()
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC python/module.cpp python/bind_island.cpp python/bind_planet.cpp python/bind_civ.cpp python/bind_town.cpp python/bind_local_watershed.cpp python/bind_terrain_study.cpp python/bind_bank_curve.cpp python/bind_island_body.cpp)
  target_link_libraries(_core PRIVATE skyisle_core)
  set(SKYISLE_PYTHON_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../skyisle_gen" CACHE PATH "Python扩展输出目录；长任务占用旧内核时可指定隔离版本")
  set(_pkg ${SKYISLE_PYTHON_OUTPUT_DIR})
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${_pkg}
    LIBRARY_OUTPUT_DIRECTORY_DEBUG ${_pkg}
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${_pkg}
    RUNTIME_OUTPUT_DIRECTORY ${_pkg}
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${_pkg}
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${_pkg})
endif()
