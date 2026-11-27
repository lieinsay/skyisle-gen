# 生成器源码导览

先找实际入口，再沿输入、状态和产物定位。字段的单位与版本见 [数据契约](DATA-GUIDE.md)，规则缘由见 [设计记录](DESIGN-NOTES.md)。

| 从哪里启动 | 从哪里追下去 |
| --- | --- |
| `skyisle run` / `skyisle stage` | [CLI](../skyisle_gen/cli.py) → [行星管线](../skyisle_gen/pipeline.py) → [阶段适配](../skyisle_gen/stages) → [行星核心](../core/src/planet) |
| `skyisle island <节点>` / 操作台 `/api/island` | [CLI](../skyisle_gen/cli.py) 或 [操作台服务](../skyisle_gen/web/server.py) → [岛群编排](../skyisle_gen/island/__init__.py) → [Python 桥](../skyisle_gen/island/engine.py) → [岛群核心](../core/src/island/generate.cpp) |
| 州渚内置剧情或进程内生成 | [州渚架构与开局入口](../../../docs/ARCHITECTURE.md) → [进程内生成与出包](../../../src/gen_core.cpp) → [岛群核心 API](../core/include/skyisle/island/generate.hpp) |

## 生成业务

- **行星**从 ① 历法与零点、② 风带、③ 岛群与板块、④ 局地气候，推到 ⑤ 障碍、⑥ 航路、⑦ 文明中心、⑧ 文化扩散、⑨ 政治。各步返回相应的结果结构，例如 `stage4` 返回 `Climate`。相对降水、年雨毫米和季节份额分别有自己的字段。查看 [地理与气候接口](../core/include/skyisle/planet/planet.hpp) 和 [航路与社会接口](../core/include/skyisle/planet/civ.hpp)。
- **岛群**从 `NodeInputs` 和 `PlanetView` 取得本群标量及全星球约束。`generate` 依次完成原生地形、汇流和河湖、资源、气候与第 `year` 年逐日天气，再算聚落与河网。`GenerationOptions` 的格距用 m，`Group.res_km` 用 km，天气随机流带年份。`GeneratedGroup` 返回细版计算结果及水系完成时采样的粗版，按格距去重并从粗到细排列。查看 [输入类型](../core/include/skyisle/island/types.hpp)、[请求与结果](../core/include/skyisle/island/generate.hpp) 和 [生成顺序](../core/src/island/generate.cpp)。

## 运行编排与状态

- **行星**由 `pipeline.run` 持有本次 `Context`，计算阶段键链并落 `config.resolved.toml`。遇到第一个 C++ 阶段缓存未命中时，将配置转成一份核心 `Config`，交给各阶段的 `compute`。调用 `write` 并更新 `_meta.json` 成功后，管线登记该步原生结果。`engine.part` 先查进程内缓存（run 路径、阶段、键），再从已写产物恢复。⑩ 读取盘上的阶段产物，出图并生成九格表和验收报告。查看 [管线编排](../skyisle_gen/pipeline.py) 和 [原生对象缓存](../skyisle_gen/engine.py)。
- **岛群**从 run 的配置快照与①②③④阶段键确认来源。`resolve_island_settings` 合并默认值、快照和当次 `--set`，整群调用使用自己持有的配置。`products_stale` 用覆盖前的版本戳及天气年份判断是否重算。带岛群覆盖的产物在 `meta.config_overrides` 留下有效覆盖项，供操作台刷新后恢复。原生输入来自①③④，完整生成还能读取⑥邻边与⑨人口、邦都。查看 [岛群配置与版本戳](../skyisle_gen/island/__init__.py)、[原生输入拼装](../skyisle_gen/island/engine.py) 和 [操作台调度](../skyisle_gen/web/server.py)。

## 底层 API 与文件读写

- **调用边界**将配置展成 `num`、`vec`、`str` 表。行星用 `planet_config`，岛群用 `flat_config` 并转换板块键名。nanobind 把表转成核心 `Config`，将结果转回数组和字典。州渚从出厂 `config.tsv` 读同类配置表，按世界和节点提交整群请求，将返回值转到游戏导出层。查看 [配置结构](../core/include/skyisle/config.hpp)、[行星绑定](../core/python/bind_planet.cpp)、[社会绑定](../core/python/bind_civ.cpp)、[岛群绑定](../core/python/bind_island.cpp) 和 [州渚配置入口](../../../src/gen_config.cpp)。
- **文件边界**由行星各步的 `write` 固定字段、精度和顺序。岛群的 `output`、`climate`、`resources` 写 `terrain.npz`、`rivers.json`、`island.json`、逐日天气及预览。州渚的 `gen_export` 转为游戏文件，由 `GroupWorld` 经 Godot 读入。开局细包随游戏发货，按需生成采用当前核心和对应世界的配置。查看 [岛群写出](../skyisle_gen/island/output.py)、[游戏导出](../../../src/gen_export.cpp) 和 [游戏读包](../../../src/world.cpp)。

## 验证入口

1. 行星用独立输出目录运行同一组 `run --seed` 和 `check --run`，种子取 42、7、2026。用 `docs/probes/diff_runs.py <改前 run> <改后 run>` 核对①–⑨，再核对配置快照、阶段键和受影响的⑩产物。缓存命中、强制重跑及对象读回见 [行星测试](../tests/test_pipeline.py)、[地理与气候测试](../tests/test_core_p6c.py) 和 [社会层测试](../tests/test_core_p6d.py)。
2. 岛群在同一行星输入、节点、格距和年份上用 `island <节点>` 与 `island check <节点>`。比较两个 `islands/<节点>`，包括栅格、ID、河段顺序及逐日天气。粗版另比同源降采样和天气。查看 [对照脚本](probes/diff_runs.py)、[岛群验收](../skyisle_gen/island/check.py) 和 [同源粗版测试](../tests/test_lod_capture.py)。
3. C++ 改动沿项目约定重编并跑自检。涉及州渚进程内生成时，用 `zhouzhu_gen group` 读取发货 `config.tsv`，将细包和粗版写到独立输出目录做前后对照。正式故事包可由州渚的 `source_rivers`、`world_lakes`、`story_lods` 等组按各自契约核对。查看 [生成器约定](../AGENTS.md)、[州渚原生命令](../../../tools/zhouzhu_gen.cpp) 和 [州渚测试入口](../../../tests/core_tests.cpp)。
