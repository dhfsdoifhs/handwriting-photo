"""Private per-page handoff between the image tool, visual review and delivery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

from measure_page import LIGHT_PAPERS, PAPERS, measure, overlap_lines, plan, possible_copy, spacing
from review import check_applicability, inspect_file, require, review, visual
from page_checks import (add_diagnostics, dotted_sheet, effective_lines, examples, grid_check, mark_plan, paper_checks,
                         mark_counts, run_width, softness_reference, read_text,
                         glyph_checks, script_checks, strike_checks, transcript_errors, transcript_key, unruled_comparison)

FIELDS = ["pitch/width", "ink/pitch", "gap/ink", "gap_fraction"]
NEXT = {
    "generate": "核对底稿和同字串，按实拍生成首稿，打开成图后用 rate 记录。",
    "verify_overlap": "按百分比核对可疑行和指定正文。混入旧字用 confirm --error，确需相同或误报用 confirm --expected 说明位置。无需重新出图或打分。",
    "verify_paper": "放大核对 paper_review 及 matches 涉及的全部位置。确有错误用 confirm --error，符合要求用 confirm --expected 说明位置。无需另出稿。",
    "repair": "对照核定正文，在 repair_file 上修复所列错误，核对整页后用 rate 记录新稿。",
    "revise": "从 best_file 和本人原图找对应行，按 change 改一项。生成新图、读回、再用 rate。",
    "recheck": "重新打开 best_file，从末行向上独立读回，用 recheck 复评同一张。不要再生成。",
    "pass": "复评通过。用 finish 导出选中稿。",
    "keep_best": "已到停止条件。用 finish 导出选中稿，说明剩余差距或缺项。",
    "insufficient_evidence": "缺测且已评项目无可定位偏差。用 finish 导出，说明不可判定 95。",
    "no_valid_draft": "没有正确稿可导出。说明问题并交付已核对文字。",
}
DELIVER = {"pass", "keep_best", "insufficient_evidence"}
FAINT_NOTE = "按图高百分比核对淡线附近的文字、图表和短式。新增位置只供目视检查，不参与评分或划改折算。"
SHADE_NOTE = ("已预选明暗不均的实线纸。按局部纸面亮度测量，paper_levels 是纸面亮度估计的第 10 和 90 百分位。"
              "用 ink_y_pct 按图高百分比看原笔迹，measured_y_pct 是对齐横线后的位置。"
              "high_y_pct 为前一行下方可能跨格的笔画，未作独立一行。核对分母、高起笔的短句和阴影边界。"
              "同页原样、试稿和留出页统一方法，不能按得分换纸型。")
LIGHT_NOTE = ("已预选淡横线纸。仅纸面定位用较浅阈值，正文仍按原墨色条件测量。"
              "原图复查用 ink_y_pct，按图高百分比定位每行墨迹。measured_y_pct 沿纸格对齐，两者逐行对应。留意图表、分式和框边。"
              "本页原样、试稿和留出页统一方法，不能换纸型择高分。")
COPY_NOTE = "纸面比例、墨迹分布和至少两行位置高度重合。已排除疑似副本，请目视核实。不能据此判断书写者身份。"


def read_transcription(job, path):
    require("target" in job, "本页没有 --target，无法核对 --readback")
    require(path is not None, "本页已锁定底稿，需另存本稿读回文字并提供 --readback")
    source = Path(job["target"]["source"])
    require(path.resolve() != source and not (source.is_file() and path.samefile(source)),
            "请独立看图读回，不可将底稿文件用作读回")
    return read_text(path)


def reject_review(job, number, error, readback=None):
    """Disqualify a previously accepted observation. Keep file, evidence and count."""
    require("pending" not in job, "请先 confirm 核对当前待确认稿")
    require(type(number) is int and 1 <= number <= len(job["rounds"]), "请核对要撤回的稿号")
    require(isinstance(error, str) and error.strip(), "请写明后来发现的错误及位置")
    old = job["rounds"][number-1]
    require(all(old["checks"]) and all(old.get("recheck", old)["checks"]),
            "该稿已是错稿，不可重复撤回")
    record = dict(file=old["file"], sha256=old["sha256"], checks=[False]*3,
                  error=error.strip(), prior_review=old)
    if readback is not None:
        differences = transcript_errors(job["target"]["text"], read_transcription(job, readback))
        require(differences, "新读回与底稿一致。确认非文字错误时只用 --error 说明位置")
        record.update(transcript_match=False, error="。".join([error.strip(), *differences]))
    job["rounds"][number-1] = record


def review_input(args, job):
    """Compare a separate visual transcription, never claim automatic OCR."""
    path = getattr(args, "readback", None)
    count, mix = mark_counts(getattr(args, "seen_marks", None))
    if args.error is not None:
        require(path is None and count is None, "确认错稿时只用 --error 指明位置")
        return observation(args)
    issues, evidence = [], {}
    if "target" in job:
        expected = job["target"]["text"]
        observed = read_transcription(job, path)
        differences = transcript_errors(expected, observed)
        evidence["transcript_match"] = not differences
    else:
        require(path is None, "本页没有 --target，无法核对 --readback")
        differences = []
    if "marks" in job:
        require(type(count) is int and count >= 0, "本页需用 --seen-marks 报告目视核实的改笔处数")
        evidence["seen_marks"] = count
        if count != job["marks"]:
            issues.append(f"改笔要求 {job['marks']} 处，实际读到 {count} 处")
        if "mark_mix" in job:
            require(mix is not None, "请按数字/汉字/符号分别核对，如 --seen-marks 1/1/1")
            evidence["seen_mix"] = mix
            if mix != job["mark_mix"]:
                issues.append(f"数字/汉字/符号划改要求 {job['mark_mix']}，实际读到 {mix}")
    else:
        require(count is None, "未指定 --marks 时不需要 --seen-marks")
    # Word and number boundaries can be significant. Never auto-accept a
    # mismatch. Allow another look only when there are no other issues.
    if (differences and not issues and
            transcript_key(expected).replace(" ", "") == transcript_key(observed).replace(" ", "")):
        raise ValueError("读回仅有空格差异，本次未登记。请重看原图中的字母、数字或单位边界。"
                         "若为转录问题，独立重读后再提交同一稿。若原图有误或仍无法确认，"
                         "用 --error 记录位置。差异见 " + "。".join(differences))
    issues = differences + issues
    if issues:
        return dict(checks=[False, False, False], error="。".join(issues), **evidence)
    obs = observation(args)
    check_applicability(job, obs)
    return dict(obs, **evidence)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(src, dest, expected):
    """Exclusive copy. A repeated export can only return the same verified file."""
    if dest.exists():
        require(dest.is_file() and digest(dest) == expected, "目标已有不同文件，请换一个文件名")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as inp, dest.open("xb") as out:
        try:
            shutil.copyfileobj(inp, out)
            out.flush()
            require(digest(dest) == expected, "文件在复制时改变")
        except Exception:
            out.close()
            dest.unlink()
            raise


def layout_guide(median, dot, aspect, first, last, lines):
    """Plan in page percentages. Never fit a long answer by changing the pitch."""
    step, slots, pages, endpoint = plan(median, lines, first, aspect, last)
    grid = dict(pitch_pct=round(step, 2), ink_height_pct=round(step*median[1], 2),
                capacity=slots, pages=pages, first_pct=first, last_written_pct=round(endpoint, 2))
    if dot is not None:
        grid["dot_above_pct"] = round(step*dot, 2)
        grid["gap_to_next_dot_pct"] = round(step*(1-dot), 2)
        grid["first_pairs_pct"] = [[round(first+step*(i-dot), 2), round(first+step*i, 2)]
                                   for i in range(min(2, slots))]
        if first < step*dot:
            grid["check"] = "首条点线在画面外。先看可写范围，重选首行或画幅。"
    grid["note"] = ("位置按画面高度百分比估算，含中间空行。以目标纸格为准，不把数字写在纸上。"
                    + ("分题换页，别把字行压扁。" if pages > 1 else ""))
    return grid


def start(args):
    require(args.limit > 0, "稿数必须为正整数")
    target = getattr(args, "target", None)
    marks, mix = mark_counts(getattr(args, "marks", None))
    sample_marks = getattr(args, "sample_marks", None)
    written_lines = getattr(args, "written_lines", None)
    softness = getattr(args, "softness", None)
    require(sample_marks is None or marks is None, "固定处数和样本折算只能选一个")
    require(sample_marks is not None or written_lines is None, "只在使用 --sample-marks 时指定 --written-lines")
    plan_args = [getattr(args, k, None) for k in ("aspect", "first", "last", "lines")]
    planning = any(v is not None for v in plan_args)
    template = getattr(args, "template", None)
    sheet = None
    if template is not None:
        aspect, first, last, lines = plan_args
        require(args.paper=="dotted" and aspect is not None and lines is not None and lines>0,
                "--template 需要带页眉的 dotted 纸型、--aspect 和 --lines")
        require(first is None and last is None, "自动量底纸与手动指定 --first、--last 二选一")
        sheet = dotted_sheet(template, aspect)
        plan_args[1:3] = [sheet["first"],sheet["last"]]
    if planning:
        require(all(v is not None for v in plan_args), "规划落行时一起传入 --aspect --first --last --lines")
        aspect, first, last, lines = plan_args
        require(0 < aspect <= 10 and 0 <= first < last <= 100 and lines > 0, "请核对画幅、首末行和所需格数")
    refs, hashes, rows, observed, positions, blue = [], [], [], [], [], []
    usable, spans, widths, pixels, plain = [], [], [], [], []
    known, excluded, faint, light = [], [], [], []
    reserve = getattr(args, "reserve", None)
    require(not reserve or args.paper != "manual", "纯目视模式无法复算疏密")
    screen = args.paper != "manual" and (len(args.reference)>1 or bool(reserve))
    pages = PageData(patterns=screen)
    for idx, p in enumerate(args.reference,1):
        path = p.resolve(strict=True)
        sha, row = pages.read(path, args.paper)
        details, guide, profiles = pages.rows[path], pages.guides[path], pages.profiles[path]
        fingerprint = guide.get("pixels")
        if sha.hex() in hashes or (fingerprint and fingerprint in pixels):
            require(sample_marks is None, "样本有重复，请去重后重数划改")
            continue
        pattern = guide.get("pattern")
        suspect = possible_copy(pattern, profiles, known)
        if suspect:
            require(sample_marks is None, f"输入第 {idx} 页疑似第 {suspect['matches']} 页的副本，请核对去重后重数划改")
            excluded.append(dict(input_index=idx, **suspect))
            continue
        known.append((idx, pattern, profiles))
        refs.append(str(path))
        hashes.append(sha.hex())
        if guide.get("faint_rules"):
            faint.append(dict(reference=len(refs), **guide["faint_rules"]))
        if args.paper in LIGHT_PAPERS:
            light.append(dict(reference=len(refs), used=row is not None, **guide.get("light_grid",{})))
        if fingerprint:
            pixels.append(fingerprint)
        if guide.get("unruled"):
            plain.append(guide["unruled"])
            spans.append(guide["unruled"]["full_lines"])
        else:
            spans.append(effective_lines(details) if row is not None else None)
        if args.paper == "plain-blue":
            blue.append(dict(reference=len(refs), share=guide.get("blue_share"), used=row is not None))
        if row is not None:
            rows.append(row)
            observed.append(details)
            usable.append((len(refs), details))
            width = run_width(guide)
            if width is not None:
                widths.append(width)
            if "dot_from_base" in guide:
                positions.append(guide["dot_from_base"])
    job = dict(paper=args.paper, limit=args.limit, references=refs, hashes=hashes, rounds=[])
    if pixels:
        job["reference_pixels"] = pixels
    info = dict(action="generate", references=len(refs), usable_references=len(rows),
                limit=args.limit, python=sys.executable, metrics=FIELDS)
    if excluded:
        info["possible_copies"] = dict(excluded=excluded, note=COPY_NOTE)
    if faint:
        info["faint_rules"] = dict(references=faint, note=FAINT_NOTE)
    if light:
        info["light_grid"] = dict(references=light, note=SHADE_NOTE if args.paper=="ruled-shade" else LIGHT_NOTE)
    if target is not None:
        content = read_text(target)
        job["target"] = dict(source=str(target.resolve()), text=content)
        info["target_chars"] = len(transcript_key(content))
        risks = script_checks(content)
        if risks:
            info["script_checks"] = risks
        locations = glyph_checks(content)
        if locations:
            info["glyph_checks"] = locations
    if marks is not None:
        info["marks"] = job["marks"] = marks
        if mix is not None:
            info["mark_mix"] = job["mark_mix"] = mix
    if sample_marks is not None:
        info["s_marks"] = mark_plan(sample_marks, spans, written_lines)
    if softness is not None:
        info["softness"] = softness_reference(softness)
    if widths:
        info["run_width"] = round(float(np.median(widths)),4)
    if blue:
        info["blue_ink"] = blue
    if plain:
        info["unruled"] = unruled_comparison(plain)
    if rows:
        med = np.median(rows, axis=0)
        info["median"] = med.round(4).tolist()
        anchors = examples(usable, med)
        if anchors:
            info["inspect_references"] = anchors
    if len(rows) >= 5:
        _, lo, _, hi = spacing(med, rows)
        info["band"] = [lo.round(4).tolist(), hi.round(4).tolist()]
    else:
        info["missing"] = "不足五张可测原样或仅作目视对比，本页不计疏密分。"
    cues = writing_cues(observed)
    if cues:
        info["writing"] = cues
    dot = float(np.median(positions)) if positions else None
    if dot is not None:
        info["paper_guide"] = dict(samples=len(positions), dot_from_base=dot,
                                   note="以相邻实线间距为一格，点线在本行实线上方的距离。先目视核对。")
    if planning and (rows or sheet or plain):
        measurements = med.copy() if rows else [0., 0.]
        if not rows and plain:
            cue = info["unruled"]["median"]
            measurements = [cue["pitch_width"], cue["ink_pitch"]]
        if sheet:
            measurements[0] = sheet["pitch_width"]
        sheet_dot = sheet.get("dot") if sheet else None
        grid = layout_guide(measurements, sheet_dot if sheet_dot is not None else dot,
                            aspect, first, last, lines)
        if not rows and not plain:
            del grid["ink_height_pct"]
        if not rows and plain:
            grid["check"] = "短缝不足。按无格文本带估算落行，须目视核对段落和字行。"
        if sheet:
            grid["template_rules"] = sheet["detected"]
            grid["double_borders"] = sheet["double_borders"]
            grid["first_pct"] = round(first,2)
            grid["last_available_pct"] = round(last,2)
            grid["check_template"] = "按原纸宽度保留页眉页脚，首条连续线视为上边界。目视查验首末格，另纸、裁切或误检时按实际格子。"
        info["layout"] = grid
    if reserve:
        # Any photo supplied as an extra camera or paper example is also seen.
        for extra in (template, softness):
            if extra is not None:
                pages.read(extra.resolve(strict=True), args.paper)
        control, skipped, copies, manifest = inspect_controls(job, args.folder.resolve(), pages, reserve)
        job["reserved"] = manifest
        info["reserve"] = dict(supplied=len(manifest), usable=len(control), unmeasured=len(skipped),
                               possible_copies=len(copies), ready=len(control)>=5,
                               note="仅预检页数。定稿后用 status --reserved 核对原批次，缺测不补分。")
    job["initial"] = {k:v for k,v in info.items() if k != "python"}
    return job, info


def observation(args):
    if args.error is not None:
        require(args.error.strip() and not args.scores and not args.notes,
                "错稿只提供 --error 及具体位置，不填视觉分")
        return dict(checks=[False, False, False], error=args.error)
    require(args.scores and args.notes, "正确稿需提供 --scores 四组分数和 --notes 四条依据")
    scores = []
    for group in args.scores:
        require(all(c in "0123456789x" for c in group),
                "按 5、3、3、2 位分组，每项用一位整数或 x 表示缺测")
        scores.append([int(c) if c != "x" else None for c in group])
    obs = dict(checks=[True, True, True], visual=scores, notes=args.notes)
    visual(obs)
    return obs


def load(folder):
    job = json.loads((folder / "review.json").read_text(encoding="utf-8-sig"))
    require(len(job["references"]) == len(job["hashes"]), "原样列表不完整")
    for name, sha in zip(job["references"], job["hashes"]):
        require(digest(Path(name)) == sha, "原始样本已变化，请先恢复原图")
    for draft in job["rounds"] + ([job["pending"]] if "pending" in job else []):
        path = (folder / draft["file"]).resolve(strict=True)
        require(path.parent == folder and digest(path) == draft["sha256"],
                "某稿文件位置或内容改变，不能据旧分导出")
    return job


def save(folder, job):
    # Preserve the last complete session if writing the next JSON fails.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as f:
        json.dump(job, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(f.name, folder / "review.json")


def inspect_rows(path, paper):
    """Point the reviewer to real long lines. These extremes never enter the score."""
    rows = []
    measure(path, paper, rows)
    return row_locations(rows)


def row_locations(rows):
    rows = [row for row in rows if row[1] >= 6]
    if len(rows) < 2:
        return None
    ordered = sorted(rows, key=lambda row: row[2][3])
    def line(row):
        return dict(y_percent=round(100*row[0], 1), gaps=row[1],
                    gap_fraction=round(float(row[2][3]), 3))
    return {"closer": line(ordered[0]), "wider": line(ordered[-1]),
            "note": "以图顶为 0%，查看这两行的连笔和停顿。分式、长短行需分开看，不按单行判分。"}


def writing_cues(sources, candidate=None):
    """Summarise ruled pages independently. Do not reward or penalise these cues."""
    def summary(lines):
        samples = [r[3] for r in lines if len(r)>3 and r[3] is not None]
        if len(samples)<5:
            return None
        low, middle, high = np.percentile(samples,[25,50,75],axis=0)
        return np.r_[middle[:2], (high-low)[2:]]

    usable = [v for lines in sources if (v := summary(lines)) is not None]
    if not usable:
        return None
    names = ["笔画相对粗细", "字脚离线", "行首变化", "行长变化"]
    med = np.median(usable, axis=0)
    result = dict(samples=len(usable), median=dict(zip(names,med.round(4).tolist())),
                  note="仅供同类横线纸目视定位，不计分。前两项按格距，后两项按检测区宽度。")
    if candidate is None:
        return result
    v = summary(candidate)
    if v is None:
        return None
    result["observed"] = dict(zip(names,v.round(4).tolist()))
    # Ignore ordinary variation and small differences near the sampling limit.
    # A brief equation may not have the same span as prose.
    spread = np.maximum(2*np.median(abs(np.asarray(usable)-med), axis=0),
                        [.009, .035, .04, .08])
    tips = []
    if v[1] > med[1]+spread[1]:
        tips.append("字脚偏高。看普通字和短式，向实线落笔，保持字高，不要把分母拖到下一行。")
    elif v[1] < med[1]-spread[1]:
        tips.append("字脚偏低。核对普通字是否过多压线，排除分式的影响。")
    if v[0] > med[0]+spread[0]:
        tips.append("墨迹看起来偏粗。先看同一个字母的细竖和对焦，避免用加粗来填缝。")
    elif v[0] < med[0]-spread[0]:
        tips.append("墨迹看起来偏细。先检查曝光和笔尖宽度，不要逐字描边。")
    if v[2] < med[2]-spread[2]:
        tips.append("起笔较齐。按样本让续式有时缩进、有时回到左边。")
    if v[3] < med[3]-spread[3]:
        tips.append("行尾变化小。若篇幅可比，找一处短句接写，另留一行短结论。")
    if v[2] > med[2]+spread[2] or v[3] > med[3]+spread[3]:
        tips.append("行首或行长变化偏大。先看正文长短和用户的排版档位，再决定是否收回过大的跳进。")
    result["hints"] = tips
    return result


class PageData:
    """Reuse analysis only inside this command. Never save line profiles."""
    def __init__(self, collect=False, focus=False, patterns=False):
        self.collect = collect or patterns
        self.patterns = patterns
        self.focus = focus
        self.results = {}
        self.rows = {}
        self.profiles = {}
        self.guides = {}

    def read(self, path, paper):
        if path not in self.results:
            self.rows[path] = []
            self.profiles[path] = [] if self.collect else None
            self.guides[path] = {"want_edge": self.focus, "want_pattern": self.patterns,
                                 "check_faint": True}
            self.results[path] = inspect_file(path, paper, profiles=self.profiles[path],
                                              details=self.rows[path], guide=self.guides[path])
        return self.results[path]

    def overlaps(self, path, refs):
        matches = []
        for i, ref in enumerate(refs, 1):
            pairs = overlap_lines(self.profiles[path], self.profiles[ref])
            if pairs:
                matches.append(dict(reference=i, source_file=str(ref), lines=pairs))
        return matches


def state(job, folder, pages):
    result = page_state(job, folder, pages)
    if "target" in job:
        risks = script_checks(job["target"]["text"])
        if risks:
            result["script_checks"] = risks
        locations = glyph_checks(job["target"]["text"])
        if locations:
            result["glyph_checks"] = locations
    if result["action"] in {"generate", "repair", "revise", "recheck"}:
        if "target" in job:
            result["target_chars"] = len(transcript_key(job["target"]["text"]))
        if "marks" in job:
            result["marks"] = job["marks"]
        if "mark_mix" in job:
            result["mark_mix"] = job["mark_mix"]
        if "s_marks" in job.get("initial",{}):
            result["s_marks"] = job["initial"]["s_marks"]
    return result


def page_state(job, folder, pages):
    if "pending" in job:
        draft = job["pending"]
        if "paper_review" in draft:
            return dict(action="verify_paper", round=len(job["rounds"])+1,
                        draft_file=str(folder / draft["file"]), paper_review=draft["paper_review"],
                        matches=draft.get("overlap", []),
                        note="可能受模糊、阴影或透视影响，只提示肉眼检查。有重合行时一起复核。")
        return dict(action="verify_overlap", round=len(job["rounds"])+1,
                    draft_file=str(folder / draft["file"]), matches=draft["overlap"],
                    note="同一张原样至少两行的墨迹分布与本稿高度重合。图顶为 0%。仅供查漏，不计相似分。")
    if not job["rounds"]:
        return dict(job.get("initial", {}), action="generate", limit=job["limit"])
    result = review(job, folder, reader=pages.read)
    for record, draft in zip(result["history"],job["rounds"]):
        guide = pages.guides[folder / draft["file"]]
        if job["paper"] == "dotted":
            questions = paper_checks(job.get("initial", {}), guide)
            grid=grid_check(job.get("initial",{}).get("layout"), guide,
                            job.get("target",{}).get("text",""))
            if grid:
                record["grid_check"]=grid
            if questions:
                record["paper_review"] = questions
                if "verification_note" in draft:
                    record["verification_note"] = draft["verification_note"]
        if "warning" in guide:
            record["paper_guide"] = {k: guide[k] for k in ("dot_from_base","checked_intervals","warning") if k in guide}
        if job["paper"] == "plain-blue":
            record["blue_share"] = guide.get("blue_share")
        if guide.get("faint_rules"):
            record["faint_rules"] = dict(**guide["faint_rules"], note=FAINT_NOTE)
        if job["paper"] in LIGHT_PAPERS:
            note=SHADE_NOTE if job["paper"]=="ruled-shade" else LIGHT_NOTE
            record["light_grid"] = dict(**guide.get("light_grid",{}),note=note)
    if result["action"] == "repair":
        result["repair_file"] = str(folder / job["rounds"][-1]["file"])
    if result["action"] == "revise" and "error" in result["history"][-1]:
        result["failed_file"] = str(folder / job["rounds"][-1]["file"])
        result["repair_option"] = "若仅一处可局部修复且其他方面有明显改善，可在错稿上只修该处。否则回到最佳正确稿。修后重新核全页并登记，不能交付原错稿。"
    if result["best"]:
        add_diagnostics(result, job, pages, folder)
        best = job["rounds"][result["best"]-1]
        result["best_file"] = str(folder / best["file"])
        if "near_tie" in result:
            other = job["rounds"][result["near_tie"]["alternate"]-1]
            result["near_tie"]["alternate_file"] = str(folder / other["file"])
            check_margin(job, folder, pages, result)
        selected = result["history"][result["best"]-1]
        if result["action"] == "revise" and "paper_guide" in selected and "verification_note" not in best:
            initial = job.get("initial", {})
            result.update(category="纸面", change=selected["paper_guide"]["warning"],
                          evidence=selected["paper_guide"])
            result["target_guide"] = initial.get("paper_guide")
            if "layout" in initial:
                result["layout"] = initial["layout"]
            result["paper_fix"] = "只给原纸作图像参考，从已校对稿读回正确文字。避免把带错格的试稿作为图像参考。"
        cues = writing_cues([pages.rows[folder / path] for path in job["references"]],
                            pages.rows[folder / best["file"]])
        if cues:
            result["writing"] = cues
        if "trend_only" in selected:
            result["trend_note"] = "实拍不足五张，趋势只用于定位。先目视确认，不据此评分或决定胜负。"
        if result["action"] == "revise" and ("spacing" in selected or "trend_only" in selected):
            probes = row_locations(pages.rows[folder / best["file"]])
            if probes:
                result["inspect_best"] = probes
    return result


def check_margin(job, folder, pages, result):
    """Vary only the reference set of the two fixed finalists. Preserve all scores."""
    pair = result["near_tie"]
    records = [result["history"][pair[k]-1] for k in ("selected", "alternate")]
    if any("spacing" not in r for r in records):
        return
    samples = {}
    for name in job["references"]:
        digest, row = pages.results[folder/name]
        if row is not None:
            samples[digest] = row
    refs = list(samples.values())
    if len(refs) < 6:
        return
    values = [pages.results[folder/job["rounds"][r["round"]-1]["file"]][1] for r in records]
    # The four reviewed parts already account for the lower score on recheck.
    visual = [sum(v for k,v in r["parts"].items() if k != "疏密" and v is not None)
              for r in records]
    margins = []
    for i in range(len(refs)):
        subset = refs[:i] + refs[i+1:]
        totals = [round(base + float(spacing(row, subset)[0].sum()), 4)
                  for base, row in zip(visual, values)]
        margins.append(round(totals[0]-totals[1], 4))
    pair["leave_one_out"] = dict(
        usable=len(refs), minimum=min(margins), maximum=max(margins),
        selected_ahead=sum(d>0 for d in margins), tied=margins.count(0),
        alternate_ahead=sum(d<0 for d in margins),
        note="每次少用一页可测原样，固定目测分，复算两稿总分差。仅检查这批原样的影响，"
             "不能代替独立留出验证，不改分或改选。")


def compare_close_spacing(pair, drafts):
    """Compare just the two already selected rounds, even if earlier ones failed."""
    numbers = {r["round"]: r for r in drafts}
    choice, other = pair["selected"], pair["alternate"]
    info = dict(selected=choice, alternate=other)
    if any(numbers[i][group] is None for i in (choice, other) for group in ("primary","holdout")):
        info["missing"] = "近分两稿中有疏密缺测，不比较先后。"
        return info
    delta = {key: round(numbers[choice][key] - numbers[other][key], 4)
             for key in ("primary", "holdout")}
    info["delta"] = delta
    product = delta["primary"] * delta["holdout"]
    if product < 0:
        info["comparison"] = "两稿疏密的先后随参考页改变，不能据此改选或认定其中一稿更稳定。"
    elif product == 0:
        info["comparison"] = "至少一组中两稿疏密持平，不能据此区分高低。"
    else:
        info["comparison"] = "两组疏密的先后一致，选中稿均" + ("高于" if delta["primary"] > 0 else "低于") + "另一稿。"
    return info


def inspect_controls(job, folder, pages, paths):
    """Keep reserved vectors separate from the primary references and prompts."""
    seen = {digest for digest, _ in pages.results.values()}
    pixels = {g["pixels"] for g in pages.guides.values() if g.get("pixels")}
    known = []
    def remember(path, label):
        known.append((label, pages.guides[path].get("pattern"), pages.profiles[path]))
    for index, name in enumerate(job["references"], 1):
        remember(folder / name, {"reference":index})
    for index, draft in enumerate(job["rounds"], 1):
        remember(folder / draft["file"], {"round":index})
    control, skipped, excluded, manifest = [], [], [], []
    for index, path in enumerate(paths, 1):
        source = path.resolve(strict=True)
        digest, vector = pages.read(source, job["paper"])
        signature = pages.guides[source].get("pixels")
        manifest.append(dict(file=str(source), sha256=digest.hex(), pixels=signature))
        require(digest not in seen and (not signature or signature not in pixels),
                f"留出样本第 {index} 页与原样、试稿或另一留出页重复，请核对原始文件")
        seen.add(digest)
        if signature:
            pixels.add(signature)
        suspect = possible_copy(pages.guides[source].get("pattern"), pages.profiles[source], known)
        if suspect:
            excluded.append(dict(input_index=index, **suspect))
            continue
        remember(source, {"holdout":index})
        if vector is None:
            skipped.append(index)
        else:
            control.append(vector)
    return control, skipped, excluded, manifest


def check_holdout(job, folder, pages, result, paths):
    """Only compare drafts after selection. Never feed the controls into ranking."""
    require(result["action"] in DELIVER, "选稿尚未确定，留出的原样请在定稿后再看")
    require(job["paper"] != "manual", "纯目视模式无法复算疏密")
    if paths is None:
        require(job.get("reserved"), "本页未预留原样，可用 status --holdout 指定另留的照片")
        paths = [Path(item["file"]) for item in job["reserved"]]
    else:
        require("reserved" not in job, "本页已锁定留出组，请用 status --reserved 核对原批次")
    control, skipped, excluded, manifest = inspect_controls(job, folder, pages, paths)
    if "reserved" in job:
        require(job["reserved"] == manifest, "留出的原样已变化，请先恢复原文件")
    report = dict(selected=result["best"], supplied=len(paths), usable=len(control),
                  unmeasured=skipped, maximum=25, drafts=[],
                  note="只复算疏密。不能验证书写者身份、同页裁切或是否参与过出图。"
                       "不改变原分、选稿、缺项或达标状态。")
    if excluded:
        report["possible_copies"] = dict(excluded=excluded, note=COPY_NOTE)
    if len(control) < 5:
        report["missing"] = "可测留出页不足五张，不能给出独立疏密分。"
        if skipped:
            report["unmeasured_details"] = [
                dict(input_index=i, measured_rows=len(pages.rows[Path(manifest[i-1]["file"])]))
                for i in skipped]
        return report
    refs = [pages.results[folder / name][1] for name in job["references"]]
    refs = [v for v in refs if v is not None]
    if len(refs) >= 5:
        # Identify disjoint trimmed bands, not statistical significance.
        _, lo, _, hi = spacing(refs[0], refs)
        _, other_lo, _, other_hi = spacing(control[0], control)
        report["separate_bands"] = [label for label, gap in
                                    zip(FIELDS, (hi < other_lo) | (other_hi < lo)) if gap]

    def points(row, samples):
        return round(float(spacing(row, samples)[0].sum()), 4)

    for draft, record in zip(job["rounds"], result["history"]):
        if "error" in record:
            continue
        number = record["round"]
        row = pages.results[folder / draft["file"]][1]
        original = points(row, refs) if "spacing" in record else None
        reserved = points(row, control) if row is not None else None
        report["drafts"].append(dict(round=number, primary=original, holdout=reserved))
    if "near_tie" in result:
        report["near_pair"] = compare_close_spacing(result["near_tie"], report["drafts"])
    first = report["drafts"][0]
    best = next(r for r in report["drafts"] if r["round"] == result["best"])
    report["baseline"] = first["round"]
    if best is first:
        report["comparison"] = "选中稿就是首个正确稿，不能比较前后变化。"
    elif any(r[k] is None for r in (first, best) for k in ("primary", "holdout")):
        report["comparison"] = "首个正确稿或选中稿缺测，不能判定两组变化方向。"
    else:
        delta = {k: round(best[k]-first[k], 4) for k in ("primary", "holdout")}
        report["delta"] = delta
        product = delta["primary"] * delta["holdout"]
        if product < 0:
            report["comparison"] = "两组变化方向相反，需检查题型、行长和取景差异，不能据此声称稳定改善。"
        elif product == 0:
            report["comparison"] = "至少一组疏密分持平，没有一致的变化方向。"
        else:
            report["comparison"] = ("两组疏密分均提高。" if delta["holdout"] > 0
                                    else "两组疏密分均降低。")
    return report


def process(args):
    folder = args.folder.resolve()
    op = args.command
    def with_strikes(job, result):
        items = getattr(args, "strike", None)
        if not items:
            return result
        require("target" in job, "--strike 需要已锁定的 --target 底稿")
        require(job.get("marks") != 0, "本页已指定零处划改")
        return dict(result, strike_checks=strike_checks(job["target"]["text"], items))

    if op == "start":
        require(not folder.exists(), "该目录已存在。用 status 查看已有任务，新页请用新目录")
        job, result = start(args)
        result = with_strikes(job, result)
        folder.mkdir(parents=True)
        save(folder, job)
        return result

    job = load(folder)
    reserved = getattr(args, "reserved", False)
    holdout = getattr(args, "holdout", None)
    pages = PageData(collect=op == "rate" and args.checked and job["paper"] != "manual",
                     focus="softness" in job.get("initial",{}),
                     patterns=op=="status" and bool(holdout or reserved))
    if op == "reject":
        reject_review(job, args.number, args.error, getattr(args, "readback", None))
        after = state(job, folder, pages)
        after["rejected_round"] = args.number
        save(folder, job)
        return after
    before = state(job, folder, pages)
    action = before["action"]
    if op == "status":
        if holdout or reserved:
            require(not (holdout and reserved), "一次只核对一个留出组")
            before["holdout"] = check_holdout(job, folder, pages, before, holdout)
        return with_strikes(job, before)
    if op == "confirm":
        require(action in {"verify_overlap", "verify_paper"}, "没有等待确认的试稿")
        draft = job.pop("pending")
        if args.error is not None:
            require(args.error.strip(), "请指出纸样或内容错误的具体位置")
            draft.update(checks=[False]*3, error=args.error)
            del draft["visual"], draft["notes"]
        else:
            require(args.expected and args.expected.strip(), "请说明核对位置和保留依据")
            if "overlap" in draft:
                draft["overlap_note"] = args.expected
            if "paper_review" in draft:
                draft["verification_note"] = args.expected
        job["rounds"].append(draft)
        after = state(job, folder, pages)
        save(folder, job)
        return after
    require("pending" not in job, "先用 status 查看纸样或可疑行，再用 confirm 核对")
    if op == "finish":
        require(action in DELIVER, "尚不可交付，当前动作 " + action)
        src = Path(before["best_file"])
        dst = args.output.absolute()
        require(dst.suffix.lower() == src.suffix, "请沿用选中稿文件扩展名 " + src.suffix)
        sha = job["rounds"][before["best"]-1]["sha256"]
        snapshot(src, dst, sha)
        exported = dict(action=action, selected=before["best"], rounds=len(job["rounds"]),
                        output=str(dst), sha256=sha, score=before["history"][before["best"]-1])
        if "near_tie" in before:
            exported["near_tie"] = before["near_tie"]
        return exported

    obs = review_input(args, job)
    if op == "recheck":
        require(action == "recheck", "当前无需复评，请按 status 行动")
        job["rounds"][before["best"]-1]["recheck"] = obs
    else:
        require(action in {"generate", "repair", "revise"}, "当前不能添加新稿，先查看 status")
        src = args.image.resolve(strict=True)
        with Image.open(src) as im:
            suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(im.format)
            require(suffix, "试稿需为 PNG、JPEG 或 WebP")
            im.verify()
        sha = digest(src)
        require(sha not in job["hashes"], "不能把原样当成试稿")
        require(all(d["sha256"] != sha for d in job["rounds"]), "已登记该图，请查看 status")
        pages.read(src, job["paper"])
        pixels = pages.guides[src].get("pixels")
        for item in job.get("reserved", []):
            require(item["sha256"] != sha and (not pixels or item["pixels"] != pixels),
                    "不能把留出原样当成试稿")
        if pixels:
            require(pixels not in job.get("reference_pixels", []), "试稿与原样的像素相同")
            # Older sessions may have hashed opaque alpha or grey RGB channels.
            # Reuse the same cache as the scoring pass for those originals.
            for name in job["references"]:
                pages.read(folder/name, job["paper"])
                require(pages.guides[folder/name].get("pixels") != pixels,
                        "试稿与原样的像素相同")
            require(all(pages.guides[folder/d["file"]].get("pixels") != pixels
                        for d in job["rounds"]), "图像像素相同，不能作为新稿")
        name = f"draft-{len(job['rounds'])+1:02d}-{sha[:10]}{suffix}"
        draft = dict(file=name, sha256=sha, **obs)
        job["rounds"].append(draft)
        snapshot(src, folder / name, sha)
        # Reuse the verified analysis only if the source did not change.
        require(pages.results[src][0].hex() == sha, "生成图在分析时发生了变化")
        for cache in (pages.rows, pages.guides, pages.results, pages.profiles):
            cache[folder/name] = cache[src]
    after = state(job, folder, pages)
    if pages.collect and all(obs["checks"]):
        matches = pages.overlaps(folder / name, [folder / ref for ref in job["references"]])
        questions = after["history"][-1].get("paper_review")
        if matches:
            draft["overlap"] = matches
        if questions:
            draft["paper_review"] = questions
        if matches or questions:
            job["pending"] = job["rounds"].pop()
            after = state(job, folder, pages)
    save(folder, job)
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for op in ("start", "rate", "confirm", "recheck", "reject", "status", "finish"):
        p = commands.add_parser(op)
        p.add_argument("folder", type=Path, help="private directory for one page")
        if op in ("start", "status"):
            p.add_argument("--strike", action="append", help="check one proposed deletion against the target, repeat per item")
        if op == "status":
            controls = p.add_mutually_exclusive_group()
            controls.add_argument("--holdout", type=Path, nargs="+", help="other same-writer pages for a read-only spacing check after selection")
            controls.add_argument("--reserved", action="store_true", help="check the set locked at start, after selection")
        if op == "start":
            p.add_argument("--paper", required=True, choices=(*PAPERS, "manual"))
            p.add_argument("--reference", required=True, nargs="+", type=Path)
            p.add_argument("--reserve", type=Path, nargs="+", help="lock optional held-out pages and preview counts only")
            p.add_argument("--limit", type=int, default=5)
            p.add_argument("--target", type=Path, help="UTF-8 approved visible text for independent readback")
            p.add_argument("--marks", help="exact total, or digits/Han/symbols e.g. 1/1/1")
            p.add_argument("--sample-marks", type=int, help="preset S, visible cancellations on comparable pages")
            p.add_argument("--written-lines", type=float, help="preset S, estimated equivalent full lines in new text")
            p.add_argument("--softness", type=Path, help="photo used only for edge contrast, never handwriting")
            p.add_argument("--template", type=Path, help="dotted sheet with top border for --aspect and --lines")
            p.add_argument("--aspect", type=float, help="target width / height")
            p.add_argument("--first", type=float, help="first baseline, percent from top")
            p.add_argument("--last", type=float, help="last available baseline, percent from top")
            p.add_argument("--lines", type=int, help="planned slots including blank lines")
        elif op == "finish":
            p.add_argument("output", type=Path)
        elif op == "reject":
            p.add_argument("--round", dest="number", type=int, required=True, help="previously accepted draft number")
            p.add_argument("--error", required=True, help="location and reason for late rejection")
            p.add_argument("--readback", type=Path, help="optional corrected reading that differs from the original target")
        elif op == "confirm":
            flags = p.add_mutually_exclusive_group(required=True)
            flags.add_argument("--expected", help="why the paper and any flagged rows are correct")
            flags.add_argument("--error", help="which paper or content check failed")
        elif op in ("rate", "recheck"):
            if op == "rate":
                p.add_argument("image", type=Path)
            flags = p.add_mutually_exclusive_group(required=True)
            flags.add_argument("--checked", action="store_true", help="content, constraints and legibility all checked")
            flags.add_argument("--error", help="location and correction of a failed check")
            p.add_argument("--readback", type=Path, help="UTF-8 independent transcription of this image")
            p.add_argument("--seen-marks", help="actual total or digits/Han/symbols as specified at start")
            p.add_argument("--scores", nargs=4, metavar=("GLYPHS", "LAYOUT", "MARKS", "PHOTO"))
            p.add_argument("--notes", nargs=4, help="specific evidence for each visual group")
    args = parser.parse_args()
    try:
        result = process(args)
        if "output" not in result:
            result["next"] = NEXT[result["action"]]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, Image.DecompressionBombError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
