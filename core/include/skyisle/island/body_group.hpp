#pragma once

#include "skyisle/island/island_body_3d.hpp"

namespace skyisle::island {

// 锁定认证布局的岸线。一次构造调查、一次水文调查，供同群所有岛复用。
void survey_body_group(const Group& native_group, const PlanetView& pv, const Config& cfg,
                       int threads, Group& structural, Group& survey);

// 保留普通整群的聚落、资源和天气。逐岛交付，调用方不必同时持有全群的连续体。
using ReceiveBody = std::function<void(const IslandBody3D&, const LocalWaterForcing&, const Group&)>;
Group generate_body_group(const NodeInputs& inp, const PlanetView& pv, const Config& cfg, int threads,
                          const ReceiveBody& receive);

} // namespace skyisle::island
