# Pysculta

**给 AI 用的 3D 建模软件。** 纯 Python、无界面、可验证的多面体建模引擎，自带 CLI、Python API 和 MCP 服务器。

Pysculta 不是"用 AI 生成一个模型"，而是**让 AI 真的能建模**：它把建模过程变成一段可读可改的文本，每执行一步就返回一份几何体检报告，出错自动回滚。AI 可以像工程师一样反复试、反复量、反复改，而不是一次性祈祷式地吐出网格。

```bash
pysculta eval part.pysculta --out part.glb --render part.png
```

![法兰盘与装配体](docs/img/assembly.png)

---

## 为什么需要它

现有的 3D 工作流对 AI 都不友好：

| 方式 | 问题 |
| --- | --- |
| 操作 Blender / Fusion 的图形界面 | 依靠像素坐标点击，无法复现，无法脚本化，一有版本更新就全部失效 |
| 文生 3D（text-to-mesh） | 输出的是不可编辑的"一块石头"，无法给出精确尺寸，也无法修改某个孔的位置 |
| 自己拼 CAD 脚本 | 几何是否水密、法线是否一致、壁厚是否过薄，全都要靠人看，AI 无法判断自己是否出错 |

Pysculta 的答案是：**给 AI 一套它擅长的语言，以及一份它能自己读懂的结果。**

### 三个核心设计

**1. 模型就是文本。** 建模语言 Pysculta-Pipe 采用 `名字 = 图元 | 操作 | 操作` 的管线写法，LLM 天生的输出形式就是文本，不需要任何多模态能力就能写对。模型可以 diff、可以 code review、可以放进 git。

**2. 每一步都有体检报告。** 每次求值返回每个部件的几何不变量：

```
flange WT=ok NM=0 V=136 F=122 g=1 vol=2.88786 bbox=(-2, -1, -0.2)..(2, 1, 0.2) size=(4, 2, 0.4)
```

`WT` 水密、`NM` 非流形边、`V/F` 点面数、`g` 亏格、`vol` 体积、`bbox/size` 包围盒。AI 不需要"看"模型，读这几个数字就知道刚才那一刀是不是切穿了。

**3. 出错自动回滚。** 默认 `strict` 模式下，任何部件只要不是水密、含非流形边、有 NaN 顶点或体积为零，整个事务就会回滚，场景保持干净。配合 `checkpoint` / `rollback` / `undo`，AI 可以放开手脚试错——试错的成本是回到上一步，而不是毁掉整个模型。

---

## 快速开始

需要 Python 3.10+。

```bash
git clone https://github.com/XDEV-CPP/WL-Pysculta.git
cd WL-Pysculta
```

**方式一：安装（获得 `pysculta` 与 `pysculta-mcp` 两个命令）**

```bash
pip install -e ./Full_Pysculta/Main
```

**方式二：不安装，直接跑**

```bash
export PYTHONPATH="$PWD/Full_Pysculta/Main"   # Windows: set PYTHONPATH=%CD%\Full_Pysculta\Main
python -m pysculta.cli version
```

依赖：`numpy`、`pillow`、`mapbox-earcut`、`fonttools`。其中 `pillow` 只在出 PNG 预览和 `text3d` 时才导入，纯几何求值与 GLB/STEP/STL/3MF/OBJ 导出不需要它。

### 第一个模型

```bash
python -m pysculta.cli eval ./Full_Pysculta/Example/flange.pysculta \
    --out flange.glb --render flange.png
```

```text
flange WT=ok NM=0 V=136 F=122 g=1 vol=2.88786 bbox=(-2, -1, -0.2)..(2, 1, 0.2) size=(4, 2, 0.4)
wrote flange.glb
wrote flange.png
```

---

## 语言长什么样

```python
# 带加强筋的支架：一次声明，逐刀成形
units("mm")
_wall = cyl(18, 40, segs=48, z0=0) | shell(3, open_top=true)

bracket = box(60, 40, 6, z0=0)
  | bevel(vertical, 3, segs=2)
  | cut(_wall, at=(0, 0, 3))
  | cut(cyl(3, 12), at=[(20, 14, 0), (-20, 14, 0)])
  | smooth(35)
```

行首的 `|` 表示续行，一条 `|` 链就是一次布尔/特征操作。变量赋值即成为场景里的命名部件；以 `_` 开头的名字是局部辅助体，不会进入场景。

带参数化与循环的齿轮组：

```python
# 啮合的渐开线直齿轮对（毫米）
units("mm")
m = 2.0
z1 = 12
z2 = 24
cd = m * (z1 + z2) / 2

def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]

_hole = cyl(2.5, 12)
pinion = gear(z1, module=m, h=8, bore=3)
wheel = gear(z2, module=m, h=8, bore=4)
  | cut(_hole, at=ring(6, 13, 4))
  | rot(0, 0, 180 / z2)
  | move(cd, 0, 0)
```

支持宏定义 `def f(x, k=1) = ...`、列表推导、标量跨次保留。**完整语法随时可以向引擎自己索取**——这是给 AI 用的关键设计，模型不必把语法背在上下文里：

```bash
python -m pysculta.cli spec                 # 完整语言参考
python -m pysculta.cli spec --topic curves  # 主题：deform / curves / uv / normals / remesh / scene
python -m pysculta.cli spec --gbnf          # GBNF 文法，用于 llama.cpp / XGrammar 约束解码
```

---

## 三种接入方式

### 1. MCP 服务器（给 AI Agent 首选）

```bash
pysculta-mcp                          # stdio，JSON-RPC 2.0
pysculta-mcp --root ./models          # 把文件写入限制在指定目录（可重复传）
pysculta-mcp --log session.jsonl      # 记录会话日志
```

客户端配置：

```json
{
  "mcpServers": {
    "pysculta": {
      "command": "pysculta-mcp",
      "args": ["--root", "."]
    }
  }
}
```

对外暴露 5 个工具：

| 工具 | 作用 |
| --- | --- |
| `eval` | 在会话场景上执行 Pipe 代码（事务化）。可传 `out=[...]` 一次完成建模、渲染、导出 |
| `inspect` | 只读查询：部件不变量、编译后的特征（平面/孔/壁厚/对称性）、lint、领域 spec |
| `tx` | 场景控制：`checkpoint` / `rollback` / `undo` / `reset` |
| `export` | 导出最后修改的部件、指定部件或整个场景 |
| `export_glb` | 交接工具：把成品写进调用方指定的目录，返回绝对路径与字节数 |

`export_glb` 是刻意与 `export` 分开的：AI 先在自己的工作目录里反复迭代，几何定稿后才把最终文件"搬"到用户指定的位置（`move_from` 会让它变成移动而非复制，不留中间产物）。

### 2. Python API

```python
import pysculta

# 一次性求值，拿到体检报告
obs = pysculta.eval_pipe("flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))")
print(obs.ok, obs.text)

# 直接拿导出字节
glb = pysculta.export_mesh("plate = box(1, 1, 0.1)", "glb")
png = pysculta.render_png_bytes("plate = box(1, 1, 0.1)", size=512, view="iso")

# 有状态会话：多轮迭代、事务、查询
from pysculta import Session

s = Session(unit="mm")
s.eval("plate = box(80, 60, 5, z0=0)")
s.eval("boss = cyl(6, 10, z0=0) | cut(cyl(3.2, 30)) | on(plate)")
s.eval("section(plate, 2.5)")          # 查询：截面环数与面积
print(s.lint())                        # 工艺体检 + 部件接触图
s.export("out.glb", scene=True)
```

### 3. 命令行

```bash
pysculta eval part.pysculta --out part.glb       # 求值并导出
pysculta eval part.pysculta --render p.png --view iso --size 1024
pysculta eval part.pysculta --draw p.svg         # 工程图式正交线稿
pysculta eval - --out part.stl                   # 从 stdin 读
pysculta lint part.pysculta                      # 只跑工艺检查
pysculta spec --topic deform                     # 查语法
```

通用参数：`--unit m|cm|mm|um|in|ft`、`--strict / --no-strict`、`--scene`（导出全部部件）、`--smooth`（自动平滑角）、`--pivot origin|center|base`。

退出码：`0` 成功，`1` 脚本错误，`2` 用法错误，`3` 几何不变量不满足。CI 里可以直接用退出码卡住"生成了破模型"的提交。

---

## 能做什么

**图元**：`box` `cyl` `cone` `sphere` `torus` `pipe` `gear`（渐开线）`thread`（螺旋螺纹）`extrude2d`（带孔）`revolve` `loft` `sweep` `tube` `arc_tube` `bezier` `nurbs` `text3d` `load`（导入 glb/obj/stl）

**布尔**：`add` `cut` `intersect` `union`，`at=` 支持单点或点列批量

**特征与编辑**：`bevel`（按边类型选择器）`shell` `solidify` `subsurf` `extrude` `inset` `mirror` `pattern_linear` `pattern_radial` `loop_cut` `bridge` `close_holes` `delete_faces` `slide` `proportional` `join` `explode` `edge_split` `triangulate` `screw` `decimate` `remesh` `bisect`

**形变**：`deform("bend" | "twist" | "taper" | "curve" | "lattice")`

**UV / 顶点色 / 蒙皮**：`unwrap("lscm" | "smart" | "cube" | "cyl" | "sphere" | "planar")`、`pack_uv`、`uv_info`、`vcolor`

**骨骼与动画**：`rig`、`pose`、`bind`（LBS / DQS）、`auto_weights`、`key`、`at(frame)`、`shape_key`、`morph`

**材质**：PBR——`color` `metallic` `roughness` `alpha` `emissive` `transmission` `ior`

**导出**：`glb`（glTF 2.0 二进制，Y-up，PBR）`obj` `stl` `3mf` `step` `svg` `png`，以及 `blend`（需要本机装有 Blender，通过 `BLENDER_BIN` 环境变量或 `PATH` 调用）

**渲染不需要显卡**：PNG 预览是纯 NumPy 软件光栅化，`view` 支持 `iso/front/back/right/left/top`，`quad` 出四视图拼图。容器里、CI 里、没有显示器的服务器上都能出图。

---

## 两个版本

仓库里有两份实现，思路上互补：

| | `Full_Pysculta` | `Minimalist_Pysculta` |
| --- | --- | --- |
| 包名 | `pysculta` | `pysculta_min` |
| 代码量 | 约 8.9k 行 | 约 6.5k 行 |
| DSL 内建函数 | 124 个 | 94 个 |
| 布尔 / 图元 / 变换 / 材质 | 完整 | 完整 |
| 骨骼、动画、形变关键帧 | 有 | 无 |
| UV 展开（LSCM）、顶点色、蒙皮 | 有 | `unwrap` 为空操作 |
| 网格编辑（`loop_cut` `bridge` `slide` 等） | 有 | 无 |
| MCP 工具 | 5 个（含 `export_glb`） | 4 个 |
| `pyproject.toml` | 有 | 无（直接 `PYTHONPATH` 使用） |

**Full** 是主力版本，功能齐全，适合真正要交付模型的场景。**Minimalist** 保留完整的建模主干（图元、布尔、倒角、抽壳、曲面细分、导出、lint、MCP），砍掉了骨骼动画和高级 UV，适合塞进上下文受限的 Agent、教学讲解，或作为二次开发的干净起点。

两者的语言子集完全兼容：Minimalist 写的脚本可以直接在 Full 里跑，反之不成立。

---

## 仓库结构

```
Pysculta/
├── Full_Pysculta/
│   ├── Main/
│   │   ├── pyproject.toml
│   │   └── pysculta/
│   │       ├── lang/          # Pysculta-Pipe 词法、解析、求值
│   │       ├── io/            # glb / step / 3mf / stl / obj 读写
│   │       ├── primitives.py  # 图元生成
│   │       ├── ops.py         # 变换、倒角、抽壳、形变、曲线
│   │       ├── edit.py        # 拓扑编辑（loop_cut、bridge、挤出、三角化）
│   │       ├── csg.py         # BSP 树布尔运算
│   │       ├── mesh.py        # 半边风格网格与不变量计算
│   │       ├── selectors.py   # 边/面选择器
│   │       ├── uv.py          # UV 展开与打包
│   │       ├── rig.py         # 骨骼与蒙皮
│   │       ├── anim.py        # 关键帧与形变键
│   │       ├── lint.py        # 几何特征识别与工艺检查
│   │       ├── render.py      # 软件光栅化 PNG / SVG
│   │       ├── scene.py       # 场景、快照、观测
│   │       ├── api.py         # Session 门面
│   │       ├── cli.py         # 命令行
│   │       └── mcp_server.py  # MCP stdio 服务
│   └── Example/               # flange / bolt / enclosure / gears / assembly / mug / teacup.py
└── Minimalist_Pysculta/
    ├── Main/pysculta_min/
    └── Example/
```

---

## 设计取舍

**为什么是纯 Python + NumPy，而不是 C++ 内核？**
目标是让 AI 能在任何地方跑起来、能被读懂、能被改。纯 Python 意味着不需要编译、没有 ABI 问题、装完即用，而且所有的几何逻辑都是可读的源码——Agent 遇到问题时能直接翻代码，而不是面对一个黑盒二进制。代价是速度：布尔运算是 BSP 树算法，密集网格上的复杂组合会到秒级。

**为什么没有图形界面？**
界面是给人的。AI 需要的是"执行 + 反馈"的闭环，而这个闭环通过文本协议就够了。省掉 GUI 也让整个引擎可以在容器、CI、远程服务器里无头运行。

**为什么强调水密（watertight）？**
3D 打印和后续 CAD 处理都要求封闭实体。一个看不见的破洞会让切片软件或下游流程直接失败。所以引擎默认把"不水密"当作硬错误，而不是一个警告。

**为什么 `strict` 默认开启？**
因为 AI 会犯错，而且不一定知道自己犯了错。与其让一个坏部件静静躺在场景里污染后续所有操作，不如立刻回滚，让错误在发生的那一步就暴露。

---

## 已知限制

- 布尔运算是 BSP 多边形裁剪：极密集网格的联合运算会退化为快速合并，并在 `warnings` 里提示"重叠体积被计算了两次"。
- `deform` 系列是切片式形变；大角度形变需要显式抬高 `subdivs`，否则轮廓会塌陷（`spec --topic deform` 里有说明）。
- `.step` 与 `.3mf` 只写几何，不写法线和材质。
- 没有内置布尔历史树；模型是"求值结果"，不是一个可回溯的参数化实体。需要版本控制请用 git 管 `.pysculta` 源文件。
- `text3d` 依赖系统里存在一款 TrueType 字体，找不到时会明确报错。

---

## 样例

下面每张图都是引擎自己渲染的，源码就在 `Example/` 里，可以直接跑。

| | | |
| :---: | :---: | :---: |
| ![](docs/img/flange.png)<br>**法兰盘** | ![](docs/img/enclosure.png)<br>**机壳** | ![](docs/img/mug.png)<br>**马克杯** |
| ![](docs/img/gears.png)<br>**齿轮对** | ![](docs/img/assembly.png)<br>**装配体** | ![](docs/img/teacup.png)<br>**青花瓷杯** |

### 法兰盘 —— 最基础的一刀

```python
# 5-hole brushed steel mounting flange
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.25, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
```

一个盒子，五次挖孔，其中四次用 `at=[...]` 一点列批量完成。末行的 `section()` 是查询：报告 6 个截面环、面积 6.44，AI 由此可以确认孔真的挖穿了，而不是只"看起来"挖了。

### 机壳 —— 倒角 + 抽壳

```python
# Beveled hollow electronics enclosure
enclosure = box(3.0, 2.0, 1.0, z0=0)
  | bevel(vertical, 0.2, segs=3)
  | shell(0.15, open_top=true)
  | mat("anodized_teal", color=(0.18, 0.56, 0.60), metallic=0.7, roughness=0.35)
```

`bevel` 的第一个参数是**边选择器**（`vertical` / `horizontal` / `top_rim` / `sharp:<角度>` 等），不是坐标。这是让语言对 AI 友好的关键：给"竖边"这种语义标签比给一串边索引可靠得多。加个参数 `segs` 就能把倒角变成圆角。

结果是一个壁厚 0.15 的中空壳，`WT=ok`、体积 2.0677 —— 两个数字就能确认抽壳没把模型搞破。

### 马克杯 —— 扫掠出把手

```python
# Ceramic mug: shelled body plus swept arc handle
_body = cyl(0.5, 1.0, segs=32, z0=0) | shell(0.08, open_top=true)
_handle = arc_tube(center=(0.48, 0, 0.5), rx=0.26, rz=0.28, start=-85, end=85, r=0.065)
mug = _body | add(_handle)
  | mat("terracotta", color=(0.72, 0.36, 0.24), metallic=0.0, roughness=0.72)
```

下划线开头的 `_body`、`_handle` 是**局部辅助体**，不会进入场景，只有 `mug` 会被导出。布尔运算的形状叠在一起，视觉上是一个整体；`add` 之后引擎自动检查是否水密。

### 齿轮对 —— 参数与循环

```python
# Meshing involute spur gear pair (millimetres)
units("mm")
m = 2.0
z1 = 12
z2 = 24
h = 8.0
cd = m * (z1 + z2) / 2

def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]

_hole = cyl(2.5, h + 4)
pinion = gear(z1, module=m, h=h, bore=3, z0=0)
  | mat("steel", color=(0.62, 0.68, 0.76), metallic=0.9, roughness=0.25)
wheel = gear(z2, module=m, h=h, bore=4, z0=0)
  | cut(_hole, at=ring(6, 13, h / 2))
  | rot(0, 0, 180 / z2)
  | move(cd, 0, 0)
  | mat("brass", color=(0.82, 0.66, 0.28), metallic=0.88, roughness=0.28)
```

改 `z1`、`z2` 就能换齿数，中心距 `cd` 自动跟着变。`gear()` 是真正的渐开线齿形，不是圆柱加几块方块。`def` 宏 + 列表推导让"绕圈打 6 个孔"变成一行。

### 装配体 —— 多个命名部件

```python
# Multi-part assembly: bevelled plate, a boss sitting on it, two pins
units("mm")
plate = box(80, 60, 5, z0=0)
  | bevel(vertical, 4, segs=2)
  | cut(cyl(3, 20), at=[(-30 + 20*i, 0, 0) for i in range(4)])
  | mat("aluminium", color=(0.78, 0.80, 0.83), metallic=0.85, roughness=0.3)

boss = cyl(6, 10, segs=32, z0=0)
  | cut(cyl(3.2, 30))
  | on(plate)
  | mat("brass", color=(0.80, 0.64, 0.26), metallic=0.9, roughness=0.25)

pins = cyl(2.9, 24, segs=24) | cut(cyl(2.0, 30)) | on(plate) | align(x, center, 20) | move(0, 20, 0)
```

`on(plate)` 把部件放到另一个部件的顶面上，不用手算 Z 坐标。三个部件各自独立又彼此对齐，`--scene` 一次性导出整个装配。跑 `pysculta lint` 还会给出**接触图**：

```text
lint: 0 issue(s)
  plate <-> boss: NEAR_GAP gap=0.264832
  plate <-> pins: NEAR_GAP gap=0.368222
```

这些间隙是 `on()` 留下的配合公差，AI 可以直接读到"零件有没有真的贴上"。

### 青花瓷杯 —— 绕过 DSL，直接用 Python

`teacup.py` 不走建模语言，而是直接调内核 API：

```bash
python ./Full_Pysculta/Example/teacup.py ./out
```

一条闭合的 `(r, z)` 轮廓绕 Z 轴旋转，轮廓同时走外壁、口沿、内壁，**一次成型就是有壁厚的中空实体**，不需要布尔挖空。随后按面心位置 `(r, z, angle)` 分配材质槽，画出弦纹、莲瓣、露胎圈足。它演示了当 DSL 表达力不够时，AI 可以随时降级到 Python 层精确控制。

---

## 全部样例

```bash
python -m pysculta.cli eval ./Full_Pysculta/Example/assembly.pysculta --render assembly.png --view iso --scene
python -m pysculta.cli eval ./Full_Pysculta/Example/gears.pysculta --out gears.glb --scene
python -m pysculta.cli lint ./Full_Pysculta/Example/assembly.pysculta
python ./Full_Pysculta/Example/teacup.py ./out
```

| 文件 | 演示内容 |
| --- | --- |
| `flange.pysculta` | 基础布尔、批量挖孔、截面查询 |
| `enclosure.pysculta` | 边选择器倒角、抽壳 |
| `mug.pysculta` | 局部辅助体、扫掠曲面、多材质 |
| `bolt.pysculta` | 螺旋螺纹、六角头 |
| `gears.pysculta` | 参数化宏、列表推导、渐开线齿轮 |
| `assembly.pysculta` | 多部件场景、`on()` 装配、接触检查 |
| `teacup.py` | 直接调用内核 API、旋转成型、按面分色 |

---

## 许可

Apache License 2.0（见 [LICENSE](LICENSE) 与 `pyproject.toml`）。
