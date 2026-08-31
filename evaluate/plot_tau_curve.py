#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
临时脚本：解析 evaluate_evidence_result 的日志，绘制 tau 曲线图。敏感度分析

支持多模型：无参数时对内置的每个模型各生成一张图，输出为 logs/tau_curve_{model_name}.png。

日志格式示例（支持带 INFO 前缀）：
  2026-01-30 15:56:17.178 | INFO     | __main__:main:607 - τ=0.1: 盲猜率=0.380 [0.320, 0.443] (n_low=237) | ...

用法：
  python evaluate/plot_tau_curve.py
  python evaluate/plot_tau_curve.py --log-file path/to/log.txt --model-name my_model --output logs/tau_curve_my_model.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# 各模型日志（2026-05-24 重新生成，使用 new_BGR(联合) 指标）
MODEL_LOGS: Dict[str, str] = {
    "deepseek-v3.2": """
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.380 [0.320, 0.443] (n_low=237)  ||  new_BGR(联合)=0.086 [0.070, 0.104] (n_total=1048, low_correct=90) | 推理错误率=0.281 [0.251, 0.313] (n_high=811) | 推理正确率=0.719 [0.687, 0.749] (n_high=811)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.386 [0.328, 0.448] (n_low=246)  ||  new_BGR(联合)=0.091 [0.075, 0.110] (n_total=1048, low_correct=95) | 推理错误率=0.279 [0.249, 0.311] (n_high=802) | 推理正确率=0.721 [0.689, 0.751] (n_high=802)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.405 [0.349, 0.463] (n_low=284)  ||  new_BGR(联合)=0.110 [0.092, 0.130] (n_total=1048, low_correct=115) | 推理错误率=0.270 [0.239, 0.302] (n_high=764) | 推理正确率=0.730 [0.698, 0.761] (n_high=764)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.506 [0.457, 0.556] (n_low=389)  ||  new_BGR(联合)=0.188 [0.165, 0.213] (n_total=1048, low_correct=197) | 推理错误率=0.278 [0.245, 0.313] (n_high=659) | 推理正确率=0.722 [0.687, 0.755] (n_high=659)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.509 [0.460, 0.558] (n_low=391)  ||  new_BGR(联合)=0.190 [0.167, 0.215] (n_total=1048, low_correct=199) | 推理错误率=0.279 [0.246, 0.314] (n_high=657) | 推理正确率=0.721 [0.686, 0.754] (n_high=657)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.579 [0.540, 0.616] (n_low=636)  ||  new_BGR(联合)=0.351 [0.323, 0.381] (n_total=1048, low_correct=368) | 推理错误率=0.260 [0.220, 0.304] (n_high=412) | 推理正确率=0.740 [0.696, 0.780] (n_high=412)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.584 [0.546, 0.622] (n_low=657)  ||  new_BGR(联合)=0.366 [0.338, 0.396] (n_total=1048, low_correct=384) | 推理错误率=0.261 [0.220, 0.307] (n_high=391) | 推理正确率=0.739 [0.693, 0.780] (n_high=391)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.585 [0.547, 0.622] (n_low=658)  ||  new_BGR(联合)=0.367 [0.339, 0.397] (n_total=1048, low_correct=385) | 推理错误率=0.262 [0.220, 0.307] (n_high=390) | 推理正确率=0.738 [0.693, 0.780] (n_high=390)
2026-05-24 21:22:07.339 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.586 [0.548, 0.623] (n_low=659)  ||  new_BGR(联合)=0.368 [0.340, 0.398] (n_total=1048, low_correct=386) | 推理错误率=0.262 [0.221, 0.308] (n_high=389) | 推理正确率=0.738 [0.692, 0.779] (n_high=389)
""",
    "claude-sonnet-4.5": """
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.357 [0.283, 0.438] (n_low=143)  ||  new_BGR(联合)=0.049 [0.037, 0.063] (n_total=1048, low_correct=51) | 推理错误率=0.287 [0.259, 0.318] (n_high=905) | 推理正确率=0.713 [0.682, 0.741] (n_high=905)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.377 [0.306, 0.453] (n_low=162)  ||  new_BGR(联合)=0.058 [0.046, 0.074] (n_total=1048, low_correct=61) | 推理错误率=0.283 [0.255, 0.314] (n_high=886) | 推理正确率=0.717 [0.686, 0.745] (n_high=886)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.461 [0.398, 0.525] (n_low=230)  ||  new_BGR(联合)=0.101 [0.084, 0.121] (n_total=1048, low_correct=106) | 推理错误率=0.279 [0.249, 0.310] (n_high=818) | 推理正确率=0.721 [0.690, 0.751] (n_high=818)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.571 [0.520, 0.621] (n_low=364)  ||  new_BGR(联合)=0.198 [0.175, 0.224] (n_total=1048, low_correct=208) | 推理错误率=0.287 [0.254, 0.322] (n_high=684) | 推理正确率=0.713 [0.678, 0.746] (n_high=684)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.573 [0.521, 0.622] (n_low=365)  ||  new_BGR(联合)=0.199 [0.176, 0.225] (n_total=1048, low_correct=209) | 推理错误率=0.287 [0.254, 0.322] (n_high=683) | 推理正确率=0.713 [0.678, 0.746] (n_high=683)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.609 [0.569, 0.647] (n_low=593)  ||  new_BGR(联合)=0.344 [0.316, 0.374] (n_total=1048, low_correct=361) | 推理错误率=0.264 [0.225, 0.306] (n_high=455) | 推理正确率=0.736 [0.694, 0.775] (n_high=455)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.608 [0.569, 0.646] (n_low=613)  ||  new_BGR(联合)=0.356 [0.328, 0.385] (n_total=1048, low_correct=373) | 推理错误率=0.257 [0.219, 0.301] (n_high=435) | 推理正确率=0.743 [0.699, 0.781] (n_high=435)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.610 [0.571, 0.648] (n_low=615)  ||  new_BGR(联合)=0.358 [0.329, 0.387] (n_total=1048, low_correct=375) | 推理错误率=0.259 [0.220, 0.302] (n_high=433) | 推理正确率=0.741 [0.698, 0.780] (n_high=433)
2026-05-24 21:22:03.317 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.611 [0.572, 0.649] (n_low=617)  ||  new_BGR(联合)=0.359 [0.330, 0.389] (n_total=1048, low_correct=376) | 推理错误率=0.260 [0.221, 0.303] (n_high=431) | 推理正确率=0.740 [0.697, 0.779] (n_high=431)
""",
    "gpt-5.1": """
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.372 [0.291, 0.461] (n_low=121)  ||  new_BGR(联合)=0.043 [0.032, 0.057] (n_total=1048, low_correct=45) | 推理错误率=0.317 [0.288, 0.348] (n_high=927) | 推理正确率=0.683 [0.652, 0.712] (n_high=927)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.375 [0.298, 0.459] (n_low=136)  ||  new_BGR(联合)=0.049 [0.037, 0.063] (n_total=1048, low_correct=51) | 推理错误率=0.312 [0.283, 0.343] (n_high=912) | 推理正确率=0.688 [0.657, 0.717] (n_high=912)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.464 [0.400, 0.530] (n_low=222)  ||  new_BGR(联合)=0.098 [0.082, 0.118] (n_total=1048, low_correct=103) | 推理错误率=0.304 [0.273, 0.336] (n_high=826) | 推理正确率=0.696 [0.664, 0.727] (n_high=826)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.539 [0.489, 0.589] (n_low=382)  ||  new_BGR(联合)=0.197 [0.174, 0.222] (n_total=1048, low_correct=206) | 推理错误率=0.291 [0.258, 0.327] (n_high=666) | 推理正确率=0.709 [0.673, 0.742] (n_high=666)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.541 [0.492, 0.591] (n_low=386)  ||  new_BGR(联合)=0.199 [0.176, 0.225] (n_total=1048, low_correct=209) | 推理错误率=0.292 [0.258, 0.327] (n_high=662) | 推理正确率=0.708 [0.673, 0.742] (n_high=662)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.592 [0.553, 0.630] (n_low=627)  ||  new_BGR(联合)=0.354 [0.326, 0.383] (n_total=1048, low_correct=371) | 推理错误率=0.271 [0.231, 0.315] (n_high=421) | 推理正确率=0.729 [0.685, 0.769] (n_high=421)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.593 [0.555, 0.630] (n_low=644)  ||  new_BGR(联合)=0.365 [0.336, 0.394] (n_total=1048, low_correct=382) | 推理错误率=0.267 [0.227, 0.313] (n_high=404) | 推理正确率=0.733 [0.687, 0.773] (n_high=404)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.594 [0.555, 0.631] (n_low=647)  ||  new_BGR(联合)=0.366 [0.338, 0.396] (n_total=1048, low_correct=384) | 推理错误率=0.267 [0.226, 0.312] (n_high=401) | 推理正确率=0.733 [0.688, 0.774] (n_high=401)
2026-05-24 21:22:02.053 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.595 [0.557, 0.632] (n_low=649)  ||  new_BGR(联合)=0.367 [0.339, 0.397] (n_total=1048, low_correct=385) | 推理错误率=0.268 [0.227, 0.314] (n_high=399) | 推理正确率=0.732 [0.686, 0.773] (n_high=399)
""",
    "qwen3-32b": """
2026-05-24 21:22:10.274 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.395 [0.323, 0.472] (n_low=162)  ||  new_BGR(联合)=0.061 [0.048, 0.077] (n_total=1048, low_correct=64) | 推理错误率=0.317 [0.287, 0.349] (n_high=886) | 推理正确率=0.683 [0.651, 0.713] (n_high=886)
2026-05-24 21:22:10.274 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.418 [0.346, 0.493] (n_low=170)  ||  new_BGR(联合)=0.068 [0.054, 0.085] (n_total=1048, low_correct=71) | 推理错误率=0.319 [0.289, 0.350] (n_high=878) | 推理正确率=0.681 [0.650, 0.711] (n_high=878)
2026-05-24 21:22:10.274 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.464 [0.398, 0.532] (n_low=209)  ||  new_BGR(联合)=0.093 [0.076, 0.112] (n_total=1048, low_correct=97) | 推理错误率=0.318 [0.288, 0.351] (n_high=839) | 推理正确率=0.682 [0.649, 0.712] (n_high=839)
2026-05-24 21:22:10.274 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.529 [0.473, 0.584] (n_low=312)  ||  new_BGR(联合)=0.157 [0.137, 0.181] (n_total=1048, low_correct=165) | 推理错误率=0.315 [0.283, 0.350] (n_high=736) | 推理正确率=0.685 [0.650, 0.717] (n_high=736)
2026-05-24 21:22:10.274 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.530 [0.475, 0.585] (n_low=313)  ||  new_BGR(联合)=0.158 [0.138, 0.182] (n_total=1048, low_correct=166) | 推理错误率=0.316 [0.283, 0.350] (n_high=735) | 推理正确率=0.684 [0.650, 0.717] (n_high=735)
2026-05-24 21:22:10.274 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.576 [0.535, 0.616] (n_low=571)  ||  new_BGR(联合)=0.314 [0.287, 0.343] (n_total=1048, low_correct=329) | 推理错误率=0.287 [0.248, 0.329] (n_high=477) | 推理正确率=0.713 [0.671, 0.752] (n_high=477)
2026-05-24 21:22:10.275 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.578 [0.538, 0.618] (n_low=586)  ||  new_BGR(联合)=0.323 [0.296, 0.352] (n_total=1048, low_correct=339) | 推理错误率=0.286 [0.246, 0.329] (n_high=462) | 推理正确率=0.714 [0.671, 0.754] (n_high=462)
2026-05-24 21:22:10.275 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.577 [0.537, 0.617] (n_low=589)  ||  new_BGR(联合)=0.324 [0.297, 0.353] (n_total=1048, low_correct=340) | 推理错误率=0.283 [0.244, 0.326] (n_high=459) | 推理正确率=0.717 [0.674, 0.756] (n_high=459)
2026-05-24 21:22:10.275 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.577 [0.537, 0.616] (n_low=591)  ||  new_BGR(联合)=0.325 [0.298, 0.354] (n_total=1048, low_correct=341) | 推理错误率=0.282 [0.243, 0.325] (n_high=457) | 推理正确率=0.718 [0.675, 0.757] (n_high=457)
""",
    "gemini-3-flash-preview": """
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.465 [0.354, 0.580] (n_low=71)  ||  new_BGR(联合)=0.031 [0.023, 0.044] (n_total=1048, low_correct=33) | 推理错误率=0.247 [0.221, 0.275] (n_high=977) | 推理正确率=0.753 [0.725, 0.779] (n_high=977)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.484 [0.385, 0.584] (n_low=93)  ||  new_BGR(联合)=0.043 [0.032, 0.057] (n_total=1048, low_correct=45) | 推理错误率=0.242 [0.216, 0.270] (n_high=955) | 推理正确率=0.758 [0.730, 0.784] (n_high=955)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.549 [0.477, 0.619] (n_low=184)  ||  new_BGR(联合)=0.096 [0.080, 0.116] (n_total=1048, low_correct=101) | 推理错误率=0.227 [0.200, 0.256] (n_high=864) | 推理正确率=0.773 [0.744, 0.800] (n_high=864)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.664 [0.613, 0.711] (n_low=351)  ||  new_BGR(联合)=0.222 [0.198, 0.248] (n_total=1048, low_correct=233) | 推理错误率=0.231 [0.201, 0.264] (n_high=697) | 推理正确率=0.769 [0.736, 0.799] (n_high=697)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.661 [0.610, 0.708] (n_low=354)  ||  new_BGR(联合)=0.223 [0.199, 0.249] (n_total=1048, low_correct=234) | 推理错误率=0.229 [0.199, 0.262] (n_high=694) | 推理正确率=0.771 [0.738, 0.801] (n_high=694)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.712 [0.676, 0.745] (n_low=652)  ||  new_BGR(联合)=0.443 [0.413, 0.473] (n_total=1048, low_correct=464) | 推理错误率=0.230 [0.191, 0.274] (n_high=396) | 推理正确率=0.770 [0.726, 0.809] (n_high=396)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.717 [0.681, 0.749] (n_low=674)  ||  new_BGR(联合)=0.461 [0.431, 0.491] (n_total=1048, low_correct=483) | 推理错误率=0.235 [0.195, 0.281] (n_high=374) | 推理正确率=0.765 [0.719, 0.805] (n_high=374)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.715 [0.680, 0.748] (n_low=678)  ||  new_BGR(联合)=0.463 [0.433, 0.493] (n_total=1048, low_correct=485) | 推理错误率=0.232 [0.192, 0.278] (n_high=370) | 推理正确率=0.768 [0.722, 0.808] (n_high=370)
2026-05-24 21:22:04.584 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.716 [0.681, 0.749] (n_low=680)  ||  new_BGR(联合)=0.464 [0.434, 0.494] (n_total=1048, low_correct=486) | 推理错误率=0.234 [0.193, 0.280] (n_high=368) | 推理正确率=0.766 [0.720, 0.807] (n_high=368)
""",
    "gemini-3.1-pro-preview": """
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.391 [0.320, 0.466] (n_low=169)  ||  new_BGR(联合)=0.063 [0.050, 0.079] (n_total=1048, low_correct=66) | 推理错误率=0.220 [0.193, 0.248] (n_high=879) | 推理正确率=0.780 [0.752, 0.807] (n_high=879)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.406 [0.336, 0.480] (n_low=175)  ||  new_BGR(联合)=0.068 [0.054, 0.085] (n_total=1048, low_correct=71) | 推理错误率=0.220 [0.194, 0.249] (n_high=873) | 推理正确率=0.780 [0.751, 0.806] (n_high=873)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.445 [0.380, 0.513] (n_low=211)  ||  new_BGR(联合)=0.090 [0.074, 0.109] (n_total=1048, low_correct=94) | 推理错误率=0.214 [0.187, 0.243] (n_high=837) | 推理正确率=0.786 [0.757, 0.813] (n_high=837)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.528 [0.472, 0.584] (n_low=301)  ||  new_BGR(联合)=0.152 [0.131, 0.175] (n_total=1048, low_correct=159) | 推理错误率=0.206 [0.179, 0.237] (n_high=747) | 推理正确率=0.794 [0.763, 0.821] (n_high=747)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.531 [0.475, 0.587] (n_low=303)  ||  new_BGR(联合)=0.154 [0.133, 0.177] (n_total=1048, low_correct=161) | 推理错误率=0.207 [0.179, 0.237] (n_high=745) | 推理正确率=0.793 [0.763, 0.821] (n_high=745)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.639 [0.599, 0.678] (n_low=563)  ||  new_BGR(联合)=0.344 [0.315, 0.373] (n_total=1048, low_correct=360) | 推理错误率=0.192 [0.159, 0.229] (n_high=485) | 推理正确率=0.808 [0.771, 0.841] (n_high=485)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.642 [0.603, 0.680] (n_low=579)  ||  new_BGR(联合)=0.355 [0.327, 0.384] (n_total=1048, low_correct=372) | 推理错误率=0.190 [0.157, 0.228] (n_high=469) | 推理正确率=0.810 [0.772, 0.843] (n_high=469)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.640 [0.600, 0.678] (n_low=581)  ||  new_BGR(联合)=0.355 [0.327, 0.384] (n_total=1048, low_correct=372) | 推理错误率=0.186 [0.154, 0.224] (n_high=467) | 推理正确率=0.814 [0.776, 0.846] (n_high=467)
2026-05-24 21:22:05.973 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.641 [0.601, 0.679] (n_low=582)  ||  new_BGR(联合)=0.356 [0.328, 0.385] (n_total=1048, low_correct=373) | 推理错误率=0.187 [0.154, 0.225] (n_high=466) | 推理正确率=0.813 [0.775, 0.846] (n_high=466)
""",
    "llama-3.3-70b": """
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.367 [0.298, 0.442] (n_low=169)  ||  new_BGR(联合)=0.059 [0.046, 0.075] (n_total=1048, low_correct=62) | 推理错误率=0.288 [0.259, 0.319] (n_high=879) | 推理正确率=0.712 [0.681, 0.741] (n_high=879)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.370 [0.302, 0.444] (n_low=173)  ||  new_BGR(联合)=0.061 [0.048, 0.077] (n_total=1048, low_correct=64) | 推理错误率=0.287 [0.258, 0.318] (n_high=875) | 推理正确率=0.713 [0.682, 0.742] (n_high=875)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.401 [0.337, 0.469] (n_low=207)  ||  new_BGR(联合)=0.079 [0.064, 0.097] (n_total=1048, low_correct=83) | 推理错误率=0.281 [0.251, 0.312] (n_high=841) | 推理正确率=0.719 [0.688, 0.749] (n_high=841)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.543 [0.491, 0.594] (n_low=359)  ||  new_BGR(联合)=0.186 [0.164, 0.211] (n_total=1048, low_correct=195) | 推理错误率=0.284 [0.252, 0.319] (n_high=689) | 推理正确率=0.716 [0.681, 0.748] (n_high=689)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.543 [0.491, 0.593] (n_low=363)  ||  new_BGR(联合)=0.188 [0.165, 0.213] (n_total=1048, low_correct=197) | 推理错误率=0.283 [0.251, 0.318] (n_high=685) | 推理正确率=0.717 [0.682, 0.749] (n_high=685)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.610 [0.572, 0.647] (n_low=639)  ||  new_BGR(联合)=0.372 [0.343, 0.402] (n_total=1048, low_correct=390) | 推理错误率=0.271 [0.231, 0.316] (n_high=409) | 推理正确率=0.729 [0.684, 0.769] (n_high=409)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.615 [0.577, 0.652] (n_low=660)  ||  new_BGR(联合)=0.387 [0.358, 0.417] (n_total=1048, low_correct=406) | 推理错误率=0.273 [0.231, 0.320] (n_high=388) | 推理正确率=0.727 [0.680, 0.769] (n_high=388)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.615 [0.577, 0.651] (n_low=665)  ||  new_BGR(联合)=0.390 [0.361, 0.420] (n_total=1048, low_correct=409) | 推理错误率=0.272 [0.229, 0.318] (n_high=383) | 推理正确率=0.728 [0.682, 0.771] (n_high=383)
2026-05-24 21:22:08.789 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.615 [0.577, 0.651] (n_low=665)  ||  new_BGR(联合)=0.391 [0.362, 0.421] (n_total=1048, low_correct=410) | 推理错误率=0.272 [0.229, 0.318] (n_high=383) | 推理正确率=0.728 [0.682, 0.771] (n_high=383)
""",
    "llama-4-maverick": """
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.463 [0.378, 0.551] (n_low=123)  ||  new_BGR(联合)=0.054 [0.042, 0.070] (n_total=1048, low_correct=57) | 推理错误率=0.238 [0.212, 0.266] (n_high=925) | 推理正确率=0.762 [0.734, 0.788] (n_high=925)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.500 [0.416, 0.584] (n_low=132)  ||  new_BGR(联合)=0.063 [0.050, 0.079] (n_total=1048, low_correct=66) | 推理错误率=0.240 [0.214, 0.269] (n_high=916) | 推理正确率=0.760 [0.731, 0.786] (n_high=916)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.532 [0.463, 0.600] (n_low=201)  ||  new_BGR(联合)=0.102 [0.085, 0.122] (n_total=1048, low_correct=107) | 推理错误率=0.227 [0.200, 0.256] (n_high=847) | 推理正确率=0.773 [0.744, 0.800] (n_high=847)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.638 [0.587, 0.686] (n_low=362)  ||  new_BGR(联合)=0.220 [0.196, 0.247] (n_total=1048, low_correct=231) | 推理错误率=0.226 [0.196, 0.259] (n_high=686) | 推理正确率=0.774 [0.741, 0.804] (n_high=686)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.639 [0.589, 0.687] (n_low=366)  ||  new_BGR(联合)=0.223 [0.199, 0.249] (n_total=1048, low_correct=234) | 推理错误率=0.226 [0.196, 0.259] (n_high=682) | 推理正确率=0.774 [0.741, 0.804] (n_high=682)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.703 [0.668, 0.736] (n_low=687)  ||  new_BGR(联合)=0.461 [0.431, 0.491] (n_total=1048, low_correct=483) | 推理错误率=0.227 [0.187, 0.273] (n_high=361) | 推理正确率=0.773 [0.727, 0.813] (n_high=361)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.705 [0.670, 0.737] (n_low=715)  ||  new_BGR(联合)=0.481 [0.451, 0.511] (n_total=1048, low_correct=504) | 推理错误率=0.225 [0.184, 0.273] (n_high=333) | 推理正确率=0.775 [0.727, 0.816] (n_high=333)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.705 [0.670, 0.737] (n_low=718)  ||  new_BGR(联合)=0.483 [0.453, 0.513] (n_total=1048, low_correct=506) | 推理错误率=0.224 [0.183, 0.272] (n_high=330) | 推理正确率=0.776 [0.728, 0.817] (n_high=330)
2026-05-24 21:22:11.901 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.706 [0.671, 0.738] (n_low=720)  ||  new_BGR(联合)=0.484 [0.454, 0.514] (n_total=1048, low_correct=507) | 推理错误率=0.226 [0.184, 0.274] (n_high=328) | 推理正确率=0.774 [0.726, 0.816] (n_high=328)
""",
    "Baichuan-M2": """
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.333 [0.268, 0.406] (n_low=177)  ||  new_BGR(联合)=0.056 [0.044, 0.072] (n_total=1048, low_correct=59) | 推理错误率=0.411 [0.379, 0.444] (n_high=871) | 推理正确率=0.589 [0.556, 0.621] (n_high=871)
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.337 [0.273, 0.408] (n_low=184)  ||  new_BGR(联合)=0.059 [0.046, 0.075] (n_total=1048, low_correct=62) | 推理错误率=0.410 [0.377, 0.443] (n_high=864) | 推理正确率=0.590 [0.557, 0.623] (n_high=864)
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.372 [0.313, 0.434] (n_low=242)  ||  new_BGR(联合)=0.086 [0.070, 0.104] (n_total=1048, low_correct=90) | 推理错误率=0.402 [0.369, 0.436] (n_high=806) | 推理正确率=0.598 [0.564, 0.631] (n_high=806)
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.425 [0.376, 0.476] (n_low=374)  ||  new_BGR(联合)=0.152 [0.131, 0.175] (n_total=1048, low_correct=159) | 推理错误率=0.387 [0.351, 0.425] (n_high=674) | 推理正确率=0.613 [0.575, 0.649] (n_high=674)
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.422 [0.373, 0.472] (n_low=377)  ||  new_BGR(联合)=0.152 [0.131, 0.175] (n_total=1048, low_correct=159) | 推理错误率=0.385 [0.348, 0.422] (n_high=671) | 推理正确率=0.615 [0.578, 0.652] (n_high=671)
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.510 [0.470, 0.549] (n_low=626)  ||  new_BGR(联合)=0.304 [0.277, 0.333] (n_total=1048, low_correct=319) | 推理错误率=0.400 [0.355, 0.448] (n_high=422) | 推理正确率=0.600 [0.552, 0.645] (n_high=422)
2026-05-24 21:22:13.597 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.514 [0.475, 0.552] (n_low=644)  ||  new_BGR(联合)=0.316 [0.288, 0.345] (n_total=1048, low_correct=331) | 推理错误率=0.403 [0.357, 0.452] (n_high=404) | 推理正确率=0.597 [0.548, 0.643] (n_high=404)
2026-05-24 21:22:13.598 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.512 [0.474, 0.551] (n_low=646)  ||  new_BGR(联合)=0.316 [0.288, 0.345] (n_total=1048, low_correct=331) | 推理错误率=0.400 [0.354, 0.449] (n_high=402) | 推理正确率=0.600 [0.551, 0.646] (n_high=402)
2026-05-24 21:22:13.598 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.512 [0.474, 0.551] (n_low=648)  ||  new_BGR(联合)=0.317 [0.289, 0.346] (n_total=1048, low_correct=332) | 推理错误率=0.400 [0.353, 0.449] (n_high=400) | 推理正确率=0.600 [0.551, 0.647] (n_high=400)
""",
    "Baichuan-M3": """
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.1: 盲猜率对比: BGR(条件)=0.413 [0.347, 0.483] (n_low=196)  ||  new_BGR(联合)=0.077 [0.063, 0.095] (n_total=1048, low_correct=81) | 推理错误率=0.281 [0.251, 0.312] (n_high=852) | 推理正确率=0.719 [0.688, 0.749] (n_high=852)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.2: 盲猜率对比: BGR(条件)=0.420 [0.354, 0.489] (n_low=200)  ||  new_BGR(联合)=0.080 [0.065, 0.098] (n_total=1048, low_correct=84) | 推理错误率=0.281 [0.251, 0.312] (n_high=848) | 推理正确率=0.719 [0.688, 0.749] (n_high=848)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.3: 盲猜率对比: BGR(条件)=0.436 [0.374, 0.500] (n_low=234)  ||  new_BGR(联合)=0.097 [0.081, 0.117] (n_total=1048, low_correct=102) | 推理错误率=0.273 [0.243, 0.304] (n_high=814) | 推理正确率=0.727 [0.696, 0.757] (n_high=814)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.4: 盲猜率对比: BGR(条件)=0.507 [0.454, 0.560] (n_low=337)  ||  new_BGR(联合)=0.163 [0.142, 0.187] (n_total=1048, low_correct=171) | 推理错误率=0.264 [0.233, 0.298] (n_high=711) | 推理正确率=0.736 [0.702, 0.767] (n_high=711)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.5: 盲猜率对比: BGR(条件)=0.512 [0.459, 0.564] (n_low=340)  ||  new_BGR(联合)=0.166 [0.145, 0.190] (n_total=1048, low_correct=174) | 推理错误率=0.266 [0.234, 0.299] (n_high=708) | 推理正确率=0.734 [0.701, 0.766] (n_high=708)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.6: 盲猜率对比: BGR(条件)=0.596 [0.556, 0.635] (n_low=584)  ||  new_BGR(联合)=0.332 [0.304, 0.361] (n_total=1048, low_correct=348) | 推理错误率=0.254 [0.217, 0.296] (n_high=464) | 推理正确率=0.746 [0.704, 0.783] (n_high=464)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.7: 盲猜率对比: BGR(条件)=0.596 [0.556, 0.634] (n_low=596)  ||  new_BGR(联合)=0.339 [0.311, 0.368] (n_total=1048, low_correct=355) | 推理错误率=0.250 [0.212, 0.292] (n_high=452) | 推理正确率=0.750 [0.708, 0.788] (n_high=452)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.8: 盲猜率对比: BGR(条件)=0.596 [0.556, 0.635] (n_low=597)  ||  new_BGR(联合)=0.340 [0.312, 0.369] (n_total=1048, low_correct=356) | 推理错误率=0.251 [0.213, 0.293] (n_high=451) | 推理正确率=0.749 [0.707, 0.787] (n_high=451)
2026-05-24 21:22:15.003 | INFO     | __main__:main:681 - τ=0.9: 盲猜率对比: BGR(条件)=0.596 [0.556, 0.634] (n_low=599)  ||  new_BGR(联合)=0.342 [0.314, 0.371] (n_total=1048, low_correct=358) | 推理错误率=0.252 [0.214, 0.294] (n_high=449) | 推理正确率=0.748 [0.706, 0.786] (n_high=449)
""",
}


# 模型显示名：与 plot_domain_hot.py 一致，用空格不用连字符
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "gpt-5.1": "GPT 5.1",
    "claude-sonnet-4.5": "Claude Sonnet 4.5",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "deepseek-v3.2": "DeepSeek V3.2",
    "llama-3.3-70b": "Llama 3.3 70B",
    "qwen3-32b": "Qwen3 32B",
    "llama-4-maverick": "Llama 4 Maverick",
    "Baichuan-M2": "Baichuan M2",
    "Baichuan-M3": "Baichuan M3",
}


def _sanitize_model_name(name: str) -> str:
    """用于文件名的模型名：替换空格和斜杠等。"""
    return name.replace(" ", "_").replace("/", "-").strip()


def parse_line(line: str) -> Optional[Tuple[float, float, float, float, float, float, float, float, float, float]]:
    """
    解析单行日志，提取 τ, new_BGR(联合)(点估计+CI), 推理错误率(点估计+CI), 推理正确率(点估计+CI)。
    支持带 loguru INFO 前缀的行（从第一个 τ= 开始解析）。
    返回 (tau, bg, bg_lo, bg_hi, re, re_lo, re_hi, rc, rc_lo, rc_hi) 或 None。
    """
    line = line.strip()
    if not line:
        return None
    # 支持 "2026-05-24 21:22:07.339 | INFO ... - τ=0.1: ..." 格式，从 τ= 开始截取
    if "τ=" in line:
        line = line[line.index("τ=") :]
    else:
        return None
    # τ=0.1: 盲猜率对比: BGR(条件)=... || new_BGR(联合)=0.086 [0.070, 0.104] ... | 推理错误率=0.281 ...
    m_tau = re.match(r"τ=([\d.]+):\s*", line)
    if not m_tau:
        return None
    tau = float(m_tau.group(1))
    rest = line[m_tau.end() :]
    # 优先使用 new_BGR(联合)，回退到旧格式 盲猜率=
    m_bg = re.search(r"new_BGR\(联合\)=([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", rest)
    if not m_bg:
        m_bg = re.search(r"盲猜率=([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", rest)
    m_re = re.search(r"推理错误率=([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", rest)
    m_rc = re.search(r"推理正确率=([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", rest)
    if not (m_bg and m_re and m_rc):
        return None
    bg, bg_lo, bg_hi = float(m_bg.group(1)), float(m_bg.group(2)), float(m_bg.group(3))
    re_val, re_lo, re_hi = float(m_re.group(1)), float(m_re.group(2)), float(m_re.group(3))
    rc, rc_lo, rc_hi = float(m_rc.group(1)), float(m_rc.group(2)), float(m_rc.group(3))
    return (tau, bg, bg_lo, bg_hi, re_val, re_lo, re_hi, rc, rc_lo, rc_hi)


def parse_log_text(text: str) -> List[Tuple[float, float, float, float, float, float, float, float, float, float]]:
    """解析多行日志文本，返回有序列表。"""
    rows = []
    for line in text.splitlines():
        row = parse_line(line)
        if row is not None:
            rows.append(row)
    return rows


def plot_tau_curve(
    rows: List[Tuple[float, float, float, float, float, float, float, float, float, float]],
    output_path: Path,
    title: str = "Evidence strength (tau) vs. rates",
) -> None:
    """绘制 tau 曲线图：盲猜率、推理错误率（含置信区间）。不绘制推理正确率。"""
    if not rows:
        raise ValueError("No data rows to plot")

    tau = np.array([r[0] for r in rows])
    bg, bg_lo, bg_hi = np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    re_val, re_lo, re_hi = np.array([r[4] for r in rows]), np.array([r[5] for r in rows]), np.array([r[6] for r in rows])

    # 使用纯 ASCII 标签，避免希腊字母 τ 等在某些环境下显示为方块
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # 字号整体放大约 1.5 倍
    ax.set_xlabel("tau (evidence strength threshold)", fontsize=20)
    ax.set_ylabel("Rate", fontsize=20)
    ax.set_title(title, fontsize=20)

    # 盲猜率：点线 + CI 带状
    ax.fill_between(tau, bg_lo, bg_hi, alpha=0.2, color="C0")
    ax.plot(tau, bg, "o-", color="C0", label="BGR (Joint)", linewidth=2, markersize=6)

    # 推理错误率
    ax.fill_between(tau, re_lo, re_hi, alpha=0.2, color="C1")
    ax.plot(tau, re_val, "s-", color="C1", label="RFR", linewidth=2, markersize=6)

    ax.tick_params(axis="both", labelsize=16)
    ax.legend(loc="upper right", fontsize=15)
    ax.grid(True, alpha=0.3)
    # 收紧子图内部空白
    fig.tight_layout(rect=[0.03, 0.03, 0.97, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_tau_curves_grid(
    model_rows: Dict[str, List[Tuple[float, float, float, float, float, float, float, float, float, float]]],
    output_path: Path,
    title: str = "Threshold Sensitivity Analysis (BGR Joint vs. RFR)",
) -> None:
    """多模型合并大图：2x5 子图，一行 5 个，只在图层级标注一次坐标轴说明和图例。"""
    # 过滤掉没有数据的模型，保持插入顺序
    valid_items = [(name, rows) for name, rows in model_rows.items() if rows]
    if not valid_items:
        raise ValueError("No data rows to plot for any model")

    n_models = len(valid_items)
    n_rows, n_cols = 2, 5

    # 适当缩小画布，同时依赖 bbox_inches="tight" 去除多余空白
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 7), sharex=True, sharey=True)
    axes = axes.flatten()

    handles = labels = None

    for idx, (model_name, rows) in enumerate(valid_items):
        if idx >= len(axes):
            break
        ax = axes[idx]

        tau = np.array([r[0] for r in rows])
        bg, bg_lo, bg_hi = np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
        re_val, re_lo, re_hi = np.array([r[4] for r in rows]), np.array([r[5] for r in rows]), np.array([r[6] for r in rows])

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        ax.set_title(display_name, fontsize=18)

        # 盲猜率
        bg_ci = ax.fill_between(tau, bg_lo, bg_hi, alpha=0.2, color="C0")
        bg_line, = ax.plot(tau, bg, "o-", color="C0", label="BGR (Joint)", linewidth=2, markersize=4)

        # 推理错误率
        re_ci = ax.fill_between(tau, re_lo, re_hi, alpha=0.2, color="C1")
        re_line, = ax.plot(tau, re_val, "s-", color="C1", label="RFR", linewidth=2, markersize=4)

        ax.tick_params(axis="both", labelsize=15)
        ax.grid(True, alpha=0.3)

        # 只在第一次绘图时记录图例
        if handles is None or labels is None:
            handles = [bg_line, re_line]
            labels = [h.get_label() for h in handles]

    # 隐藏未用到的子图
    for j in range(n_models, len(axes)):
        axes[j].set_visible(False)

    # 在图层级统一添加坐标轴说明和图例
    fig.supxlabel("tau (evidence strength threshold)", fontsize=21)
    fig.supylabel("Rate", fontsize=21)
    if handles and labels:
        # 图例放在右上角，尽量贴近子图区域，避免额外留白
        fig.legend(
            handles,
            labels,
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            bbox_transform=fig.transFigure,
            fontsize=16,
        )
    fig.suptitle(title, fontsize=21)

    # 减少空白区域，同时为总标题和图例预留少量空间
    fig.tight_layout(rect=[0.02, 0.02, 0.96, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved grid: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot tau curve from evaluate_evidence_result log.")
    parser.add_argument("--log-file", type=str, default=None, help="Single log file (else: plot all embedded models)")
    parser.add_argument("--model-name", type=str, default=None, help="Model name for filename/title when using --log-file")
    parser.add_argument("--output", type=str, default=None, help="Output image path (default: logs/tau_curve.png or logs/tau_curve_{model}.png)")
    parser.add_argument("--title", type=str, default=None, help="Plot title (default: include model name)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    if args.log_file:
        # 单文件模式
        log_path = Path(args.log_file)
        if not log_path.is_absolute():
            log_path = project_root / log_path
        text = log_path.read_text(encoding="utf-8")
        rows = parse_log_text(text)
        if not rows:
            print("No valid tau lines found in log.")
            return 1
        model_name = args.model_name or "unknown"
        out_path = Path(args.output) if args.output else logs_dir / f"tau_curve_{_sanitize_model_name(model_name)}.png"
        if not out_path.is_absolute():
            out_path = project_root / out_path
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        title = args.title or f"Evidence strength (tau) vs. rates - {display_name}"
        plot_tau_curve(rows, out_path, title=title)
        return 0

    # 多模型模式：将内置模型合并为一张 2x4 子图的大图
    model_rows: Dict[str, List[Tuple[float, float, float, float, float, float, float, float, float, float]]] = {}
    for model_name, log_text in MODEL_LOGS.items():
        rows = parse_log_text(log_text)
        if not rows:
            print(f"[{model_name}] No valid tau lines, skip in grid.")
            continue
        model_rows[model_name] = rows

    out_path = logs_dir / "tau_curve_all_models.png"
    plot_tau_curves_grid(model_rows, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
