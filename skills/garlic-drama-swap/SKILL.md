---
name: 电视剧-resilia大蒜换NutriSecret大蒜
description: 电视剧-resilia大蒜换NutriSecret大蒜（原 garlic-drama-swap，Antigravity 原生看听版，默认零外部 Gemini 调用）：将竞品陈年无味大蒜软胶囊（如 Resilia Aged Odorless Garlic）竖屏戏剧短视频广告换成 NutriSecret® Aged Odorless Garlic（180 Softgels，60-Day Supply，每份 3 粒含 2,050 mg 复合物 + 180 mcg 维生素 K2 MK-7）成片。完整沿用 lymphloop-drama-swap 工作链路；全链路（首生与穿帮补做）统一走 100x 渠道 `100x-seedance-2.0`（`standard` / `720P` / `9:16`），不再使用 `minimax-h3`；因竞品与我方同为自立袋+软胶囊形态，首生与穿帮补做均默认采用原视频参考生（`--mode reference`，保留 `@视频1` 原片人物样貌、机位、光影、音色与撕封条/拉链开封、倒粒等细腻手部动作）；4 音节精准替换品牌名 `Resilia → NutriSecret`，单音节精准改服用量 `Two every morning → Three every morning`，并把倒粒与全部纯掌心软胶囊画面统一换为 3 粒半透明宝石红软胶囊（挂 `softgels_handheld`）；保留 `S-allyl cysteine`、`dark amber` 及促销/质保话术；严禁误换剧情中的医生处方药瓶与血压计；字幕清洗先定位整片精确字幕带（`subtitle_band.json`）并仅清洗字幕区域像素，严禁触动保温箱字样/血压计读数等非字幕场景文字；字幕补齐嫁接 `garlic-song-swap` 像素级原样补字幕引擎（`caption_render.py`，像素 IoU 拟合原片同字体/同字号/同位置/同描边与改词文本）；终审内置跨拼接点原声视听检查（`seam_audit.py` + `seam-review`），自动排查并本地回剪消除跨接缝叠词与丢气口；漂浮水印默认盖 `NUTRISECRET`；每批任务终审后必须交付单页三栏 Range HTTP 批量审片看板（`compare_board.py --runs ... --serve`，无首页跳转，左侧批量视频导览 + 顶部实时词级改词对照条 + 右侧跟随播放自动跳转与逐段意见输入框 + 一键复制全部意见）。触发词：电视剧-resilia大蒜换NutriSecret大蒜、garlic-drama-swap、Resilia 大蒜戏剧换品、大蒜电视剧换品。
---

# 电视剧-resilia大蒜换NutriSecret大蒜（Antigravity 原生看听 + 全链路 100x Seedance 2.0 原视频参考生版）

本插件沿用 `lymphloop-drama-swap` 的全链路架构，专为 **NutriSecret® Aged Odorless Garlic（陈年无味大蒜 + CoQ10 Ubiquinol + 橄榄叶 + 黑种草籽油 + 维生素 K2 MK-7，180 粒软胶囊，60 天用量，每日 3 粒）** 定制：
- **默认零外部 Gemini 模式**（`scripts/agent_native.py`）：当前 Agent 直接用 `read_file` 原声视听看 `.mp4` 视频与听音轨，配合本地 `faster-whisper`、LaMa 去字幕、Apple Vision / RapidOCR 与比例量尺完成全链路。
- **统一生成渠道与模式**：全链路（整段首生 + 单镜穿帮补做）统一使用 **100x `100x-seedance-2.0`（`standard` / `720P` / `9:16`）**，**不使用 `100x-minimax-h3`，禁用 `100x-seedance-2.5`**；因竞品与 NutriSecret 同为自立袋 + 椭圆形软胶囊形态，首生与穿帮补做**均默认采用原视频参考生模式（`--mode reference`）**，通过 `@视频1` 最大限度 1:1 还原原片人物样貌、机位、打光、原声音色以及撕封条/拉链开封等细腻动作，避免人物卡脱胎重画导致出戏。
- **独立插件副本**：与 `lymphloop-drama-swap`、`oil-of-oregano-drama-swap`、`mocktale-drama-swap` 完全隔离，互不修改。

> **核心规范文档**：大蒜对白、成分、3 粒服用量、软胶囊画面替换、反打背面与人脸比例锚点见 [garlic-copy-rules.md](references/garlic-copy-rules.md)；完整规则与步骤延续 [rules-now.md](references/rules-now.md)、[workflow.md](references/workflow.md)、[controlled-edit.md](references/controlled-edit.md)、[detection.md](references/detection.md)。

---

## NutriSecret Aged Odorless Garlic 固定产品事实、参考图与动作铁律

1. **产品外观与真实偏小体量**：
   - **品牌与品名**：`NutriSecret®` `AGED ODORLESS GARLIC`（红棕标 `+ CoQ10 UBIQUINOL`、橄榄绿标 `OLIVE LEAF`、深黑标 `BLACK SEED OIL`，`GARLIC, BOTANICAL & NUTRIENT FORMULA`，`2,050 mg PER SERVING`，`180 SOFTGELS | DIETARY SUPPLEMENT`）。
   - **自立袋外观**：**正面**为米白弧形中条 + 左右深红棕色（赤陶棕红）波浪侧边，下方有白蒜、绿叶、红琥珀软胶囊、黑种草籽油小碗及 4 枚图标（Heart Health / Circulatory Support / Antioxidant Support / Immune Support）；**背面**为**整体深红棕色底**，左侧白框 `Supplement Facts`（含 4 枚认证圆标），右侧 `Why NutriSecret Garlic Complex?`（`180 SOFTGELS | 60-DAY SUPPLY`）与右下白色条码框。
   - **真实偏小比例（基于实拍人脸自拍对照与真手持图）**：**袋身紧凑偏小巧**——袋身**总高度明显短于成年人整张脸**（大致从额头发际线到嘴唇/上唇高度，约成年人伸直手掌从腕纹到中指尖长度）；**袋宽约成年人双颊脸宽的 3/4～4/5**（略宽于单个成人手掌宽），高宽比约 `1.32`。
   - **内部剂型与服用量**：半透明**宝石红 / 深红琥珀色椭圆形光滑软胶囊**（`Softgels`），**每日 3 粒**（`Serving Size: 3 Softgels`，一袋 180 粒、60 份/袋，正好 60 天用量）。
2. **注册产品参考图铁律（`assets/product/profile.json`）**：
   - **自立袋镜头固定挂两张核心图**：
     - **`@图片1` `pouch_views`**（`assets/product/pouch-views.jpg`）：**无手正面 + 背面拼接图**，无任何手部遮挡，锁定完整正反面印刷文字与图案（提示词必写“不采用左右并排双图版式和灰色背景，画面里只有 1 袋”）。
     - **`@图片2` `pouch_scale`**（`assets/product/pouch-scale.jpg`）：**实拍真手持正反面比例图**（纯浅灰底），锁定偏小巧紧凑袋身相对成年人真手的比例、哑光软袋微弧质感与自然手指阴影（同样写明“不采用左右双图版式、图中的手与灰底”）。
   - **掌心 3 粒红色软胶囊参考图**：**`softgels_handheld`**（`assets/product/softgels-handheld.jpg`），用于**所有倒粒镜头**（与 `pouch_views,pouch_scale` 同传，共 3 图）及**所有无包装入镜的纯掌心软胶囊镜头**（单传 `softgels_handheld`，将原片掌心 2 粒替换为 **3 粒半透明宝石红椭圆形软胶囊**）。
   - **手机商品页**：`phone_page`（`assets/product/landing-page-phone.jpg`，NutriSecret Shop 手机详情页，用于规则 S1 手机下单镜）。
   - **成分表特写**：`supplement_facts`（`assets/product/supplement-facts.jpg`）。
   - ⚠️ **严禁上传镜像自拍原图**：人脸自拍参考图文字为水平镜像，仅用于提炼人脸比例口径，绝不作为模型输入图。
3. **每镜大小参照、正反面与剧情道具铁律**：
   - **每镜必写 `大小参照：`**（严禁厘米数、严禁拿被移除的竞品袋作参照）：画面有人脸先写人脸比例（“自立袋高度比画面中人物的整张脸略短一截、大约从额头到嘴唇高度，宽度约人物脸宽的四分之三至五分之四”），再写离产品最近的实际物体（手掌开合、咖啡杯、血压计、保温箱、处方药瓶）。
   - **正反打严格区分正面与深红棕背面**：Resilia 背面是白色底，而 NutriSecret 背面是**深红棕色底**（`@图片1` 右图）。凡反打镜头前景虚焦露出袋子背面，必须明确写“露出的自立袋背面为`@图片1`右图的深红棕色底与左侧白色成分表”，严禁漏换或错画成正面。
   - **严禁误换剧情处方药道具**：原片中的急救小棕瓶、医生开的橙色/白色处方降压药瓶（台词强调 `"Next to the pills, not instead of them"`）及血压计、无字快递箱、Coleman 保温箱均为剧情道具，**必须完整保留，严禁替换**。
4. **对白、成分、服用量与促销口径**（详见 [garlic-copy-rules.md](references/garlic-copy-rules.md)）：
   - **品牌名 4 音节 1:1 对齐**：`Resilia`（4 音节）→ **`NutriSecret`**（4 音节），如 `His is Resilia.` → `His is NutriSecret.`。
   - **服用量单音节 1:1 对齐（强制改词 + 同步改 3 粒画面）**：`Two every morning` → **`Three every morning`**（`Two` 1 音节 → `Three` 1 音节）；所有倒粒与掌心持粒画面（含无袋纯掌心特写）同步统一换成 **3 粒半透明宝石红软胶囊**。
   - **用户拍板保留项（不作冲突，一字不改）**：
     - **`S-allyl cysteine`**（含 `aged eighteen months in the dark`、`turns into S-allyl cysteine`）→ **原样保留**；
     - **`dark amber`**（含 `The real one's dark amber`、`Dark amber.`）→ **原样保留**；
     - **`Sixty days`**、血管壁/胆固醇机理、处方药搭配话术（`with the pills` / `next to the pills, not instead of them`）→ **原样保留**；
     - **促销与质保话术及贴纸**（`Limited sale: up to 70% off.`、`30-day money-back guarantee.`、`ORDER NOW.`、`Link below.`）→ **原样保留**（片尾产品大卡先生成干净 NutriSecret 摆拍，后期按原样式与位置复刻叠回贴纸）。
   - **漂浮水印**：有水印默认盖白色 **`NUTRISECRET`**，无水印直接 `watermark none`。

5. **字幕清洗铁律（仅定位字幕区域，画面其他地方一概不许动）**：
   - `caption_clean.py` / `caption_lama.py` 在清洗参考片字幕前**必须先通过口播校验 + 字幕笔画/描边像素校验定位整片精确字幕带（`RUN/plan/subtitle_band.json`）**，并把 LaMa 掩码严格硬裁切在字幕带之内；**画面其他区域像素 100% 原封不动**，严禁误洗保温箱 `WALT`、血压计 `18`/`START`、T 恤 `HANSEN FREIGHT LINES` 等场景道具文字。
6. **字幕补齐铁律（嫁接 `garlic-song-swap` 像素级原样补字幕引擎 `caption_render.py`）**：
   - `swap.py captions` 直接读取每段原片未清洗字幕时间轴与像素，通过 **像素掩码 IoU + 黑描边壳层测厚 + 1行/2行独立基线锚点** 自动拟合与原视频完全一致的字体、字号、位置、描边、柔影与逐词高亮样式（支持纯白黑描边固定基线 / 黑描边+逐词彩色高亮 / 卡拉 OK 圆角胶囊三类样式），并按 `rewrites` 精准替换为改词后文本（`Resilia → NutriSecret`、`Two every morning → Three every morning` 等），产出 `RUN/captions/preview_compare.jpg`（左原片 vs 右补齐）供 `read_file` 目视验收；严禁使用老版原始像素差值贴图（`caption_matte`）或因袋面字样误跳过补字幕。
7. **跨拼接点原声视听检查铁律（`seam_audit.py` + 本地回剪消重词与保气口）**：
   - 未改词替换段（`rewrites` 为空）默认保持**与原段严格等长（`clip_out == source_duration`）并使用原片无损原声**，且任何局部拼贴音频窗口严禁超出该段 `[source_start_s, source_end_s]`，从根源杜绝跨接点丢气口、音色跳变与边界叠词（如 `day / day`、`anything / anything`、`60 / 60`）。
   - `swap.py final-screen` 自动跑 `seam_audit.py` 扫描全部接缝（串联+左右独立头尾 Whisper 叠词检测 + RMS 气口时长对比 + 跨句超时检测），对异常接点导出带红框标记的 4.4s 跨接缝 `.mp4`，Agent 必须用 `read_file` 原声直听直看并通过本地回剪/裁点彻底修净后方可交付（`swap.py seam-review --clean`）。
8. **单页三栏批量审片看板交付铁律（每批必出，禁止首页跳转）**：
   - 凡单条或批量任务跑完终审，**必须**通过 `scripts/compare_board.py --runs RUN1 RUN2 ... --serve --port <可用端口>`（单条用 `--run RUN --serve`）交付**统一单页三栏 Range HTTP 对比看板**，严禁退回“首页链接列表再点进子页”的旧版跳转格式。
   - 看板强制具备四大固定区块与交互：
     1. **左侧栏（批量视频导览）**：多条视频竖排罗列，显示编号/ID/时长/替换段数/改词数/代表片或复用标/已填意见角标，点击在当前页即时无刷新切换；
     2. **顶部中栏（实时改词对照条）**：位于标题与统计卡之间，随播放与跳转自动同步当前替换段的词级改词对照（红删线标原词、绿底高亮标新词），无需滑动页面即可直看改词内容；无改词或原片时段直接展示本片全部改词段快捷直达按钮；
     3. **中部主区（原片 vs 成片双播 + 时间轴）**：同步播放、音轨切换、倍速、段芯片（自动居中跟随）；
     4. **右侧栏（替换段自动跟随 + 意见输入框）**：列出当前视频全部替换段卡片，默认开启「跟随播放自动跳转」，每段内置独立意见输入框与「▶ 播」按钮，实时持久化至 `localStorage` 与本地 `board_feedback.json`（`/api/feedback`），顶部提供「一键复制全部修改意见」按钮（按 `视频ID（G##：意见）` 格式汇总跨片意见）。

---

## 全链路执行顺序（`scripts/swap.py` 子命令）

| 步 | 命令 | 要点 |
|---|---|---|
| 0–1 | `init --video V --run RUN --out OUT` → `prepare` | 探帧、非整数帧率/VFR 自动规范化为严格整数 CFR |
| 1b | `competitor` → 原声视听建竞品档案 → `competitor --accept` | 标出品牌（Resilia）、白底橙波浪袋外观、反打白背/边缘露袋/手机页/掌心 2 粒等难例；排除处方药瓶 |
| 2 | `watermark none`（或 `watermark scan` → `apply`） | 无漂浮水印用 `watermark none`；有水印则盖白色 `NUTRISECRET` |
| 3–6 | `shots` → `detect-pro --import-nodes` → `screen --import-verdicts` → `merge` | 纯剧情与处方药瓶保持 `keep`；所有含竞品袋、边缘露袋、手机页、倒粒与**纯掌心 2 粒软胶囊**镜头全部标 `replace` |
| 7–7b | `scenes.py RUN` → `plan` → `swap_design.py observe` → `decide` | 切 `<15s` 段并自动吸附边界防闪回；规则表自动映射自立袋双图、倒 3 粒三图与纯掌心 3 粒单图 |
| 8–9 | `generate --refs-only` → 填五段式 + 镜内人脸/手掌 `大小参照：` → `generate --prepare-only --mute ...` → `x100_gen.py` | 仅对改品牌词句（`Resilia`）与改服用量句（`Two every morning`）消音并听审上传片；统一提交至 **`100x-seedance-2.0`（`standard` / `720P` / `9:16`）** |
| 10–10c | `read_file` 原声视听直看直听 `.mp4` → `select --audit` → 穿帮走 `shot_regen.py` 原视频参考补做（`--mode reference` + `100x-seedance-2.0`） | 逐段亲自看听，重点核验 **人物样貌/机位/光影/音色与原片一致**、撕封条/开袋与倒粒动作还原、**3 粒宝石红软胶囊粒数准确**、偏小袋身比例、反打深红棕背面与保留处方药瓶 |
| 11–12 | `finish.py --run RUN` → 审闪回、产品帧板与跨接缝音画 `.mp4` → `flashback-review --clean` & `product-review --clean` & `seam-review --clean` → `finish.py --from board` | 裁定格 → 像素级原样补字幕（`caption_render.py`，同步改 `NutriSecret` 与 `Three every morning`，验收 `preview_compare.jpg`）与片尾 4 块促销贴纸 → 回剪 → 听写门禁 + 跨接缝原声视听检查（`seam_audit.py`）→ 生成单片 `board_data.json` 与 `对比看板` |
| 13 | `compare_board.py --runs RUN1 RUN2 ... --serve --port <空闲端口>`（单条用 `--run RUN --serve`） | **每批必跑**：后台常驻启动单页三栏 Range HTTP 审片看板（左侧批量视频列表 + 顶部实时改词对照 + 右侧自动跟随替换段与意见输入框 + 一键复制全部意见），把访问地址连同全部成片路径一并交付 |
