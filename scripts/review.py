"""Local review policy. The host reads the images, supplies observations and performs edits."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from measure_page import (measure, spacing, PAPERS, PLAIN_PAPERS, displayed_pixels,
                          pixel_digest, edge_readings, mixed_gaps)

TARGET = 95
MAXIMA = ((9, 9, 7, 6, 4), (5, 5, 5), (5, 5, 5), (5, 5))
NAMES = ("字形", "布局", "改笔", "成像", "疏密")
PROMPTS = (
    "从原样选两个相同字串，逐处指明交点、开口、连笔和收笔，改写受影响的字串，保留其余内容和位置。",
    "按原样给出行首、换题和末行位置，调整接写和留白，保持字身与字串内部松紧。",
    "仅修改作废处，指定旧字、回划方向、白缝和正确续写，检查改笔能否误读成数字或符号。",
    "保留已校对正文和笔形，先核纸面与光照，再统一全页柔度，复查小字和负号。",
)
GAP = (
    ("让末行提前，减小行间距", "增大行间距，保持字形"),
    ("减小字身占格高度", "让字身稍高，落到基线"),
    ("收短连笔间距，尤其角标和括号", "分开相互粘连的笔画"),
    ("压缩同一串内的留白，保留段间空白", "恢复短字串间的窄缝，保留段间空白"),
)


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def inspect_file(path, paper, profiles=None, details=None, guide=None):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    with Image.open(path) as im:
        im.verify()
    values = None
    if paper == "manual" and guide is not None:
        try:
            with Image.open(path) as im:
                pixels = displayed_pixels(im)
                guide["pixels"] = pixel_digest(pixels)
                if guide.get("want_edge"):
                    guide["edge"] = edge_readings(pixels)
        except (OSError, ValueError, IndexError):
            pass
    elif paper != "manual":
        try:
            n, row = measure(path, paper, details=details, profiles=profiles, guide=guide)
            if n >= 5 and np.isfinite(row).all() and min(row) > 0:
                values = row
        except (OSError, ValueError, IndexError):
            pass
    return digest.digest(), values


def visual(obs):
    groups = obs["visual"]
    notes = obs["notes"]
    require(len(groups) == len(notes) == 4, "需要四组观察和四条定位说明")
    mask, points, caps = [], [], []
    for row, maxima, note in zip(groups, MAXIMA, notes):
        require(isinstance(note, str) and note.strip(), "每项需提供观察位置或缺测原因")
        require(len(row) == len(maxima), "子项数应为 5、3、3、2")
        got, cap = 0, 0
        for x, maximum in zip(row, maxima):
            mask.append(x is not None)
            if x is None:
                continue
            require(type(x) is int and 0 <= x <= maximum, "子项须为范围内的整数或 null")
            got += x
            cap += maximum
        points.append(got)
        caps.append(cap)
    return mask, points, caps


def checks(item):
    flags = item["checks"]
    require(len(flags) == 3 and all(type(v) is bool for v in flags), "需要三项布尔检查")
    if not all(flags):
        require(isinstance(item.get("error"), str) and item["error"].strip(), "未通过须写明错处")
        return item["error"]
    return None


def check_applicability(job, obs):
    """Absent evidence cannot be scored, including on a later replay."""
    plan = job.get("initial", {}).get("s_marks", {})
    if job.get("marks") == 0 or plan.get("suggested") == 0:
        require(obs["visual"][2] == [None]*3, "零改笔只检查有无，改笔分请填 xxx")
    target = job.get("target", {}).get("text")
    # Numeric Han characters, fractions, subscripts and circled digits may also
    # be numbers. Their actual role and legibility require visual inspection.
    if isinstance(target, str) and not any(c.isnumeric() for c in target):
        require(obs["visual"][0][2] is None, "核定正文没有数字，字形第三位请填 x")


def glyph_focus(values):
    """Locate the largest observed shortfall without altering a score."""
    labels = ("文字结构","字母笔势","数字轮廓","符号与分式","同字变化")
    prompts = (
        "找同一字的两次写法。先比主体高宽和部件位置，只改有差异的开口、交点或收笔。",
        "对照两处同字母的起笔、弯折和伸出基线的长度，保持大小写、上点和导数撇。",
        "对照两处数字的起笔、转角和底脚，用同一书写者的样本描述差异，分清角标和正文。",
        "找两处同类符号。核对横画长短与斜度、括号开口或分数上下的距离，保住负号和角标。",
        "比较两处同字的交点和收笔。按同一人的原样保留共同骨架，只让落笔有可见依据的变化。")
    losses = [(cap-score,(cap-score)/cap,i) for i,(score,cap) in enumerate(zip(values,MAXIMA[0]))
              if score is not None and score<cap]
    if not losses:
        return None
    _,_,i=max(losses, key=lambda x:x[:2])
    return dict(part=labels[i],score=values[i],maximum=MAXIMA[0][i],inspect=prompts[i])


def gap_change(row, refs, paper):
    parts, lo, med, hi = spacing(row, refs)
    loss = np.array([8, 4, 4, 9]) - parts
    idx = int(loss.argmax())
    if idx == 0 and paper not in PLAIN_PAPERS:
        action = "只核准底纸格数、页脚与取景宽度，避免挤压笔迹。"
    elif idx in (2,3) and mixed_gaps(row, lo, hi):
        action = "短缝宽度与占比偏向相反。分开看密集文字与公式，挑一个可比短串局部调整，别整页收放。"
    else:
        action = GAP[idx][0 if row[idx] > med[idx] else 1]
    return float(parts.sum()), {
        "metric": ("pitch/width", "ink/pitch", "gap/ink", "gap_fraction")[idx],
        "observed": round(float(row[idx]), 4),
        "band": [round(float(x[idx]), 4) for x in (lo, hi)],
        "change": action,
    }


def spacing_feedback(row, refs, paper):
    """Explain coupled effects without rescaling the score or the artwork."""
    if len(refs) >= 5:
        _, lo, med, hi = spacing(row, refs)
    else:
        # Same exploratory range as measure_page.guidance. No points.
        med = np.median(refs, axis=0)
        lo, hi = med * .85, med * 1.15
    hints = []
    if row[0] < lo[0] or row[0] > hi[0]:
        if paper in PLAIN_PAPERS:
            hints.append("先核对首末行和分段停顿，再看基线间距。")
        else:
            hints.append("先核纸格数和画幅，不改印刷行距来补偿字距。")
    if row[1] < lo[1]:
        hints.append("有效字身偏矮。保持纸格，让主笔向上伸、字脚贴近样本落点，不能再缩小字。")
    elif row[1] > hi[1]:
        hints.append("字身偏高。检查是否把角标或分式的高度套给了普通字。")
    if mixed_gaps(row, lo, hi):
        hints.append("短缝宽度和占比偏向相反。分别核对密集文字、公式及分句停顿，有的笔画可能已连在一起。只调整目视确认的一处。")
    elif row[3] > hi[3]:
        hints.append("同一串内空隙偏多。让相邻收笔和起笔靠近，保留分句停顿、段间空白与负号。")
    elif row[3] < lo[3]:
        hints.append("字串过密。参照原样恢复窄白缝，检查角标与运算符能否分开读。")
    elif row[2] > hi[2] and row[1] >= lo[1]:
        hints.append("短空隙相对字身偏宽。对照同字串的两个交接处，保留原有字高。")
    elif row[2] < lo[2] and row[1] <= hi[1]:
        hints.append("短空隙相对字身偏窄。检查相邻笔画有无误连。")
    return {"values": np.round(row, 4).tolist(),
            "delta_pct": np.round(100 * (row / med - 1), 1).tolist(),
            "hints": hints}


def crossing_note(previous, current, refs):
    """Flag overshooting a measured band without modifying a candidate's rank."""
    if "spacing" not in previous or "spacing" not in current:
        return []
    _, lo, _, hi = spacing(np.median(refs, axis=0), refs)
    a, b = (np.array(r["spacing"]["values"]) for r in (previous, current))
    across = ((a < lo) & (b > hi)) | ((b < lo) & (a > hi))
    labels = ("行距占图宽", "字身占行高", "短缝相对字高", "短缝占比")
    return [label for label, flag in zip(labels, across) if flag]


def near_tie(selected, history):
    """Report a margin smaller than one visual point, without reranking."""
    other = max((r for r in history if r["round"] != selected["round"]
                 and "earned" in r and r["possible"] == selected["possible"]),
                key=lambda r:r["earned"], default=None)
    if other is None:
        return None
    margin = round(selected["earned"] - other["earned"], 4)
    if not 0 <= margin < 1:
        return None
    delta = {key: round(value-other["parts"][key],2)
             for key,value in selected["parts"].items()
             if value is not None and other["parts"].get(key) is not None
             and value != other["parts"][key]}
    return dict(selected=selected["round"], alternate=other["round"], margin=margin,
                possible=selected["possible"], delta=delta,
                note="同页同分母，两稿相差不到一个目测分。列出选中稿减去另一稿的分项差，"
                     "正数表示选中稿较高。总分和分项分别取舍小数。先复看差异，不据此加分或改选。")


def review(job, folder, reader=None):
    require("pending" not in job, "有纸样或重合行未核对，请用 session.py status 查看")
    reader = reader or inspect_file
    paper = job["paper"]
    require(paper in (*PAPERS, "manual"), "未知纸型")
    limit = job.get("limit", 5)
    require(type(limit) is int and limit > 0, "总稿数必须为正整数")
    refs, seen, history = [], set(), []
    require(isinstance(job["references"], list), "references 需要图片列表")
    for name in job["references"]:
        digest, row = reader(folder / name, paper)
        if digest not in seen and row is not None:
            refs.append(row)
        seen.add(digest)
    require(seen, "缺少原始手写实拍")
    rounds = job["rounds"]
    require(isinstance(rounds, list) and rounds, "至少需要一稿")
    scope = best = None
    stale = 0
    focus = {}
    for number, item in enumerate(rounds, 1):
        digest, row = reader(folder / item["file"], paper)
        require(digest not in seen, "不能重复评分同一文件或使用原图充当候选")
        seen.add(digest)
        error = checks(item)
        second = item.get("recheck")
        if second is not None:
            error = checks(second) or error
        record = {"round": number}
        if "prior_review" in item:
            require(error and item["prior_review"]["file"] == item["file"]
                    and item["prior_review"]["sha256"] == item["sha256"],
                    "撤回记录与原稿不符，不能据此导出")
            record["withdrawn"] = True
        for obs in (item, second):
            if obs is None:
                continue
            for field in ("transcript_match", "seen_marks", "seen_mix"):
                if field in obs:
                    record[field] = obs[field]
        history.append(record)
        stale += 1
        if error:
            record["error"] = error
            continue
        for obs in (item, second):
            if obs is None:
                continue
            if "target" in job:
                require(obs.get("transcript_match") is True, "缺少正确稿的读回证据")
            if "marks" in job:
                require(obs.get("seen_marks") == job["marks"], "改笔处数未核对或不符合要求")
                if "mark_mix" in job:
                    require(obs.get("seen_mix") == job["mark_mix"], "数字、汉字、符号的改笔分配未核对")
        mask, points, caps = visual(item)
        check_applicability(job, item)
        require(scope is None or mask == scope, "同页评审不可变更缺测项目")
        scope = mask
        primary = points
        if second is not None:
            mask2, other, _ = visual(second)
            check_applicability(job, second)
            require(mask2 == mask, "复核需使用相同的评分项")
            points = list(map(min, points, other))
        gap = None
        if len(refs) >= 5 and row is not None:
            score, gap = gap_change(row, refs, paper)
            points.append(score)
            caps.append(25)
            record["spacing"] = spacing_feedback(row, refs, paper)
        elif refs and row is not None:
            record["trend_only"] = spacing_feedback(row, refs, paper)
        total = sum(points)
        cap = sum(caps)
        record.update(earned=round(total, 4), possible=cap,
                      parts={k: round(v, 2) for k, v in zip(NAMES, points)},
                      eligible=(cap == 100 and total >= TARGET),
                      rechecked=second is not None)
        if cap < 100:
            record["available"] = dict(zip(NAMES, caps))
            for name, maximum in zip(NAMES, caps):
                if maximum == 0:
                    record["parts"][name] = None
        if best:
            crossed = crossing_note(best[1], record, refs)
            if crossed:
                record["overshoot"] = crossed
        # Compare equivalent evidence. Do not prefer an unmeasurable candidate
        # because it happens to have fewer points available to lose.
        rank = (record["eligible"] and record["rechecked"], cap, total)
        if best is None or rank > best[0]:
            best = rank, record
            stale = 0
            losses = [c - s for c, s in zip(caps, points)]
            # For equal point losses, prefer the weaker relative group instead
            # of repeatedly defaulting to the first (letter shapes).
            idx = max(range(len(losses)), key=lambda i: (losses[i], losses[i]/max(1,caps[i])))
            if max(losses) == 0:
                focus = {}
            elif idx == 4:
                focus = {"category": NAMES[idx], **gap}
            else:
                obs = second if second is not None and other[idx] < primary[idx] else item
                focus = {"category": NAMES[idx], "evidence": obs["notes"][idx],
                         "change": PROMPTS[idx]}
                if idx==0:
                    detail=glyph_focus(obs["visual"][0])
                    if detail:
                        focus["glyph_focus"]=detail
    out = {"target": TARGET, "usable_references": len(refs), "history": history,
           "best": best[1]["round"] if best else None, "stale": stale}
    if best and best[1]["eligible"]:
        out["action"] = "pass" if best[1]["rechecked"] else "recheck"
    elif len(rounds) >= limit or (best and stale >= 2):
        out["action"] = "keep_best" if best else "no_valid_draft"
        if best:
            out["residual"] = focus
    elif not best:
        out.update(action="repair", change=history[-1]["error"])
    elif not focus:
        out.update(action="insufficient_evidence")
    else:
        out.update(action="revise", **focus)
    if best and out["action"] in {"pass", "keep_best", "insufficient_evidence"}:
        comparison = near_tie(best[1], history)
        if comparison:
            out["near_tie"] = comparison
    if best and best[1]["possible"] < 100:
        out["missing"] = "证据不全，仅报告已评项目，不折算百分比。"
    if best and stale:
        out["restore"] = best[1]["round"]
        out["avoid"] = history[-1].get("error", "上次未提升，改用另一处观察或换一种修法。")
        prev = history[-1].get("parts", {})
        drops = {k: round(v - prev[k], 2) for k, v in best[1]["parts"].items()
                 if v is not None and prev.get(k) is not None and v > prev[k]}
        if drops:
            out["failed_change"] = drops
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="private, single-page review JSON")
    ns = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        data = json.loads(ns.record.read_text(encoding="utf-8-sig"))
        result = review(data, ns.record.parent)
    except (OSError, Image.DecompressionBombError):
        parser.error("图片或记录不可读，请核对本地文件")
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "检查记录字段和格式")
    print(json.dumps(result, ensure_ascii=False, indent=2))
