# 空岛行星生成器（skyisle-gen）—— 工作约定

一颗浮空岛行星的地形、气候、水文与文明生成器（包名 `skyisle_gen`，命令 `skyisle`）。
按需查阅文档：源码调用入口见 [docs/SOURCE-GUIDE.md](docs/SOURCE-GUIDE.md)，字段与二进制契约见 [docs/DATA-GUIDE.md](docs/DATA-GUIDE.md)，现行关键设计记录见 [docs/DESIGN-NOTES.md](docs/DESIGN-NOTES.md)，世界观与形式规格见 [docs/spec/README.md](docs/spec/README.md)。历史阶段计划与早期流水均已移出工作树，可从 Git 历史追溯。

---

## 一、开发规范与红线

- **提交与验证**：原子中文提交，不夹带无关改动；文档改动不编译不跑回归；改动核心公式或默认参数后须验证 `seed 42 / 7 / 2026` 三个种子 `check` 全过（0 硬项 0 软项）。
- **主仓与只读边界**：
  - 修改前先核对子模块分支与提交（防 detached HEAD）；推送须经用户当次明确授权。
  - **已永久撤回（严禁恢复）**：2026-10-05/06 已永久删除「集水核、额外凝结供水、凝结热温泉、云雾林」；干湿分布与河水来源一律由气候、降水与 Budyko 径流解释，任何代码或文档不得恢复旧机制。
  - **聚落营建器（`town/`）**：独立参考工具，只读岛群产物、不回写、不接进管线；在用户明确要求前不接入 Zhouzhu 游戏主程序。
  - **上游只读基线**：水系统 V2 重构期间（V2-1～V2-5），不随意改动生成器算法或破坏主仓 `game/planet/seed42/` 只读契约；仅凭实测证据立项后再做针对性微调。
- **版本戳与缓存**：
  - 改了行星层阶段代码须递增 `pipeline.STAGE_VERSIONS[k]`；改了岛群 C++ 核心或输出契约须递增 `island.ISLAND_VERSION`。
  - 键语义变化时改键名，不复用旧键名读取旧快照；`out/` 与 `out-*/` 不提交。

---

## 二、环境与常用命令

- **专用 Python venv**（不要动系统公用 Python；`numpy` 锁定 `2.5.2`，不引入 `scipy/networkx/pandas`）：
  - Windows PowerShell：`$py = "$env:LOCALAPPDATA\venvs\skyisle\Scripts\python.exe"`
  - 算法全部在 `core/` 的 C++17 核心库里（Python 参考后端已于 2026-09-30 移除，tag `python-reference-final`）；改了 `core/` 须重编，且编译前确认无进程占用 `_core.*.pyd`。

```powershell
# 编译 C++ 核心与运行测试
$py core/build.py [--test] [--debug] [--clean]
$py -m pytest tests -q

# 行星十步管线与三 seed 验收
$py -m skyisle_gen.cli run --seed 42
$py -m skyisle_gen.cli stage 6 --seed 42
$py -m skyisle_gen.cli check --run out/seed42

# 第三层岛群、粗版 LOD 与聚落营建器（独立参考工具）
$py -m skyisle_gen.cli island 1165 --run out/seed42 [--year 0] [--res 100]
$py -m skyisle_gen.cli island check 1165 --run out/seed42
$py -m skyisle_gen.cli island lod --run out/seed42 --lod-res 2000,1000
$py -m skyisle_gen.cli town site 2051 --run out/seed42 --site 村037 --style 华北集村

# 3D 操作台（本地离线，禁止绑 0.0.0.0）与前后回归比对
$py -m skyisle_gen.cli serve
$py docs/probes/diff_runs.py out/seed42 out/verify42
```

- **ME Pro 远端备忘**（仅在需要远端操作时核对 SSH 与两边 `git log`）：别名 `mepro`（`10.8.0.12` / `192.168.0.116`），代码 `~/dev/skyisle-gen`，venv `~/.venvs/skyisle`，`pipeline` 与 `serve` 不并行。

---

## 三、模块速查

- **行星层 ①–⑩（`skyisle_gen/stages/` + `core/src/planet/`）**：① 历法与垂直结构 → ② 大气环流 → ③ 岛群分布与板块 → ④ 局地风与水汽降水 → ⑤ 障碍 → ⑥ 航线 → ⑦ 文明中心 → ⑧ Hägerstrand 文化特征连续场 → ⑨ 政治层（诸邦、人口、兼并史）→ ⑩ 输出（图、九格表、`check`）。节点语义均为「岛群 = 邑 = 水共同体」。
- **第三层岛群（`skyisle_gen/island/` + `core/src/island/`）**：按需生成，不进十步管线、不回灌。覆盖布局与共享群界（`layout`/`territory`）、岛形与浮高（`terrain`）、五层岩层与地貌（`strat`/`landforms`/`coast`）、Budyko 局地径流与河湖水系（`hydro`/`river`/`rivernet`）、潜水面与崖壁泉线（`water`/`groundwater`，无集水核）、16 类资源（`resources`，无火山）、四季与逐日天气（`climate`/`weather`）、聚落与水利/泊场/航船（`farmland`/`waterworks`/`market`/`settle`），以及面向 Zhouzhu 的 `ZIB1 v5` 岛体、`ZHY1` 天然水文伴生档与 `ZWW2` 前期天气。
- **聚落营建器（`skyisle_gen/town/` + `core/src/town/`）**：地形 > 合理 > 风格，12 套内置风格与 10 个形态算子，独立于管线与岛群模块。
- **配置与探针**：`config/default.toml`、`config/slots.toml`、`config/production_templates.toml`、`config/town/`；分析脚本在 `docs/probes/`。
