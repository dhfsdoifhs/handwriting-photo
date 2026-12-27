"""Local review policy. The host reads the images, supplies observations and performs edits."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from measure_page import measure, spacing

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


def inspect_file(path, paper):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    with Image.open(path) as im:
        im.verify()
    values = None
    if paper != "manual":
        try:
            n, row = measure(path, paper)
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


def gap_change(row, refs, paper):
    parts, lo, med, hi = spacing(row, refs)
    loss = np.array([8, 4, 4, 9]) - parts
    idx = int(loss.argmax())
    if idx == 0 and paper != "plain":
        action = "只核准底纸格数、页脚与取景宽度，避免挤压笔迹。"
    else:
        action = GAP[idx][0 if row[idx] > med[idx] else 1]
    return float(parts.sum()), {
        "metric": ("pitch/width", "ink/pitch", "gap/ink", "gap_fraction")[idx],
        "observed": round(float(row[idx]), 4),
        "band": [round(float(x[idx]), 4) for x in (lo, hi)],
        "change": action,
    }


def review(job, folder):
    paper = job["paper"]
    require(paper in ("dotted", "ruled", "plain", "manual"), "未知纸型")
    limit = job.get("limit", 5)
    require(type(limit) is int and limit > 0, "总稿数必须为正整数")
    refs, seen, history = [], set(), []
    require(isinstance(job["references"], list), "references 需要图片列表")
    for name in job["references"]:
        digest, row = inspect_file(folder / name, paper)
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
        digest, row = inspect_file(folder / item["file"], paper)
        require(digest not in seen, "不能重复评分同一文件或使用原图充当候选")
        seen.add(digest)
        error = checks(item)
        second = item.get("recheck")
        if second is not None:
            error = checks(second) or error
        record = {"round": number}
        history.append(record)
        stale += 1
        if error:
            record["error"] = error
            continue
        mask, points, caps = visual(item)
        require(scope is None or mask == scope, "同页评审不可变更缺测项目")
        scope = mask
        primary = points
        if second is not None:
            mask2, other, _ = visual(second)
            require(mask2 == mask, "复核需使用相同的评分项")
            points = list(map(min, points, other))
        gap = None
        if len(refs) >= 5 and row is not None:
            score, gap = gap_change(row, refs, paper)
            points.append(score)
            caps.append(25)
        total = sum(points)
        cap = sum(caps)
        record.update(earned=round(total, 4), possible=cap,
                      parts={k: round(v, 2) for k, v in zip(NAMES, points)},
                      eligible=(cap == 100 and total >= TARGET),
                      rechecked=second is not None)
        # Compare equivalent evidence. Do not prefer an unmeasurable candidate
        # because it happens to have fewer points available to lose.
        rank = (record["eligible"] and record["rechecked"], cap, total)
        if best is None or rank > best[0]:
            best = rank, record
            stale = 0
            losses = [c - s for c, s in zip(caps, points)]
            idx = losses.index(max(losses))
            if max(losses) == 0:
                focus = {}
            elif idx == 4:
                focus = {"category": NAMES[idx], **gap}
            else:
                obs = second if second is not None and other[idx] < primary[idx] else item
                focus = {"category": NAMES[idx], "evidence": obs["notes"][idx],
                         "change": PROMPTS[idx]}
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
    if best and best[1]["possible"] < 100:
        out["missing"] = "证据不全，仅报告已评项目，不折算百分比。"
    if best and stale:
        out["restore"] = best[1]["round"]
        out["avoid"] = history[-1].get("error", "上次未提升，改用另一处观察或换一种修法。")
        prev = history[-1].get("parts", {})
        drops = {k: round(v - prev[k], 2) for k, v in best[1]["parts"].items()
                 if k in prev and v > prev[k]}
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
