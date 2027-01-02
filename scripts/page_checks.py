"""Page-level observations for the reviewer. No image writing, OCR, or bonus points."""
import difflib
import math
import re
from statistics import median
import unicodedata

import numpy as np
from PIL import Image

from measure_page import displayed_pixels, edge_readings, ink_mask, locate, ruled_rows, mixed_gaps
from review import require


def read_text(path):
    value = path.read_text(encoding="utf-8-sig")
    require(value.strip(), "底稿或读回文件为空，请核对本页可见正文")
    return value


def transcript_key(value):
    """Ignore typesetting space, never fold signs, digits, case or script levels."""
    value = unicodedata.normalize("NFC", value).strip()
    # Preserve boundaries between words or consecutive numbers. Adjacent Han
    # characters and operators can move across a line without changing them.
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9]) | (?![A-Za-zÀ-ÖØ-öø-ÿ0-9])", "", value)


def strike_checks(body, items):
    """Warn about ambiguous deletions without changing exact transcript comparison."""
    def folded(s):
        # Superscripts, full-width signs and the mathematical minus can look
        # like ordinary characters at phone-photo resolution. Hints only.
        return "".join(unicodedata.normalize("NFKC", s).split()).replace("−", "-")
    lines = [folded(line) for line in body.splitlines()]
    hits = []
    for order, item in enumerate(items, 1):
        needle = folded(item)
        require(needle and len(item.strip().splitlines()) == 1, "每个 --strike 请给一个非空的单行废字或短串")
        rows = [number for number, line in enumerate(lines, 1) if needle in line]
        if rows:
            hits.append(dict(item=order, target_lines=rows[:6], total_lines=len(rows)))
    return dict(checked=len(items), overlaps=hits,
                note="按 --strike 顺序标号。若拟划去的字串也在正文中，自拟废笔可换字，指定原痕要锁定位置。"
                     "每项最多列六行，忽略空白并合并近似的上下标和全半角。仅提示，仍须独立读回正文。")


def glyph_checks(body):
    """Pick non-overlapping pairs in the target. Never return the target strings."""
    first, best = {}, {}
    def observe(kind, value, line, start, weight):
        q = (line,start+1,len(value))
        earlier = first.setdefault((kind,value),q)
        if line==earlier[0] and q[1]<earlier[1]+earlier[2]:
            return
        rank = (line!=earlier[0], weight, min(6,len(value)), line-earlier[0])
        if kind not in best or rank>best[kind][0]:
            best[kind] = rank, earlier, q

    for row,line in enumerate(body.splitlines(),1):
        # Skip list numbers. A large section number makes a poor comparison
        # with a digit in ordinary text or a denominator.
        prefix = re.match(r"\s*(?:\d+[.、．](?!\d)|[（(]\d+[）)])",line)
        start = prefix.end() if prefix else 0
        for pos in range(start,len(line)):
            c=line[pos]
            if c.isdigit():
                observe("digits",c,row,pos,int(c.isdecimal()))
            elif c in "=+−±×÷∩∪≤≥≈∈∉()（）[]{}／/⁄∕∫√∑":
                observe("symbols",c,row,pos,int(c in "／/⁄∕"))
            elif '\u3400'<=c<='\u9fff':
                for end in range(pos+1,min(len(line),pos+4)+1):
                    if not '\u3400'<=line[end-1]<='\u9fff':
                        break
                    observe("repeated",line[pos:end],row,pos,1)
        # Match whole words and simple function notation, not short arbitrary
        # substrings shared by unrelated words. Positions index the source text.
        for hit in re.finditer(r"(?:[A-Za-z]{1,8}\([A-Za-z0-9]{1,5}\))|[^\W\d_\u3400-\u9fff]+",line):
            word=hit.group()
            if len(word)<=32 and any(c.isalpha() for c in word):
                observe("repeated",word,row,hit.start(),2 if word.endswith(')') else 1)
    if not best:
        return None
    return dict(pairs={k:[dict(target_line=i,column=j,length=n) for i,j,n in (a,b)]
                       for k,(_,a,b) in best.items()},
                note="按底稿定位同一数字、符号或字串。行列从 1 起，空白也计入。"
                     "先独立读图，再查对应笔画和同字变化。位置仅供对照，不计分。")


MATH_MARKS = {"\u0304": "上横线", "\u0305": "上划线", "\u0332": "下划线",
              "\u0307": "上点", "\u0308": "双上点", "\u20d7": "向右箭头",
              "\u0302": "上尖号", "\u0303": "上波浪线", "\u0338": "斜划线"}


def different_indices(line):
    """Spot two numeric indices on the same variable without changing the readback."""
    first = {}
    for match in re.finditer(
            r"(?<![a-zA-Zα-ωΑ-Ω_])([a-zA-Zα-ωΑ-Ω])"
            r"(?:([₀-₉]+)|_(?:([0-9]+)(?![a-zA-Z0-9_])|\{([0-9]+)\}))", line):
        name, lower, plain, braced = match.groups()
        index = unicodedata.normalize("NFKC", lower) if lower else plain or braced
        if first.setdefault(name, index) != index:
            return True
    return False


def script_checks(body):
    """Flag cramped maths on the draft without presenting answers as a readback."""
    rows = []
    for number, line in enumerate(body.splitlines(), 1):
        checks = []
        if re.search(r"[₀-₉]+[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ]|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ]+[₀-₉]", line):
            checks.append("上下标")
        if re.search(r"⁻[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ]", line):
            checks.append("上标负号")
        if different_indices(line):
            checks.append("同一字母的不同数字下标")
        if re.search(r"2[zZ]|[zZ]2|1[lI]|[lI]1|0[oO]|[oO]0|5[sS]|[sS]5", line):
            checks.append("易混的数字和字母")
        if re.search(r"(?<![a-zA-Z_])[a-zα-ω][A-Z]\s*[(（]", line):
            checks.append("紧贴函数的前置字母")
        strokes = unicodedata.normalize("NFD" if re.search(r"[=±−+÷≈≥≤]", line) else "NFC", line)
        if any(c in MATH_MARKS for c in strokes):
            checks.append("附加笔画")
        if re.search(r"(?<![a-zA-Z0-9_])[a-zA-Z]_(?:[a-zA-Z0-9](?![a-zA-Z0-9_])|\{[a-zA-Z0-9]+\})", line):
            checks.append("右下标")
        if re.search(r"(?<![a-zA-Z0-9])[a-zA-Z](?:[′″]|'{1,2}(?=\s*(?:[=()＋+−*/-]|$)))", line):
            checks.append("导数撇")
        if checks and re.search(r"[/⁄∕]", line):
            checks.append("分数线")
        if checks:
            rows.append(dict(target_line=number, inspect=checks))
    if rows:
        # Repeated subscripts early on a page must not hide a later negative exponent.
        priority = {"上下标", "上标负号", "易混的数字和字母", "附加笔画", "紧贴函数的前置字母"}
        ordered = sorted(rows, key=lambda r: (priority.isdisjoint(r["inspect"]), -len(r["inspect"])))
        # A repeated cue on many rows should not crowd out a different risk.
        keep, extra, found = [], [], set()
        for item in ordered:
            (extra if found.issuperset(item["inspect"]) else keep).append(item)
            found.update(item["inspect"])
        keep = (keep + extra)[:6]
        return dict(rows=sorted(keep,key=lambda r:r["target_line"]), total=len(rows),
                    note="按底稿行号回看对应算式。辨清上下标、分数线、撇和形近字符，检查函数前的因子和字母上方的短笔。"
                         "先独立读图，再核对。仅提示易错处，不能确认图上有这些笔画。")
    return None


def difference_text(text):
    """Make a detached combining stroke visible next to its Unicode value."""
    part = text[:24]
    if part and unicodedata.category(part[0]).startswith("M"):
        part = "◌" + part
    marks = dict.fromkeys(c for c in unicodedata.normalize("NFD", text[:24])
                          if unicodedata.category(c).startswith("M"))
    labels = [f"U+{ord(c):04X} {MATH_MARKS.get(c, '组合符号')}" for c in list(marks)[:3]]
    return part + ("…" if len(text)>24 else "") + ("（" + "，".join(labels) + "）" if labels else "")


def transcript_errors(target, readback):
    want, got = map(transcript_key, (target, readback))
    if want == got:
        return []
    problems = []
    for kind, i, j, a, b in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
        if kind == "equal":
            continue
        before = want[max(0, i-8):i]
        after = want[j:j+8]
        expected, actual = want[i:j], got[a:b]
        verb = "多写" if kind == "insert" else "读成"
        problems.append(f"底稿第{i+1}字符附近「{before}【{difference_text(expected)}】{after}」"
                        + (f"{verb}「{difference_text(actual)}」" if actual else "漏写"))
        if len(problems) == 3:
            break
    return problems


def softness_reference(path):
    with Image.open(path) as image:
        return edge_readings(displayed_pixels(image))


def grid_from_rules(ys, pitch, height, width, aspect):
    """Keep both borders at the same physical scale when reframing a dotted sheet."""
    require(0 < aspect <= 10 and pitch > 0, "请核对画幅和格距")
    # A dark horizontal stroke can split one real interval into two.
    baselines = [b for i,b in enumerate(ys) if any(
        .78*pitch < b-a < 1.23*pitch for a in ys[max(0,i-2):i])]
    require(len(baselines)>=4, "连续格数不足，请改用 --first 和 --last")
    first = 100*aspect*float(baselines[0])/width
    last = 100-100*aspect*(height-float(baselines[-1]))/width
    step = 100*aspect*pitch/width
    require(0<first<last<=100 and last-first >= step, "目标画幅放不下页眉页脚，改用原幅或手动核对可写范围")
    # A slightly curved last rule can be a few pixels shy of an integer
    # number of equally spaced intervals. Use actual borders in that case.
    intervals = (last-first)/step
    if abs(intervals-round(intervals)) <= .12 and round(intervals)>=2:
        step = (last-first)/round(intervals)
    return dict(first=first, last=last,
                pitch_width=step/(100*aspect), detected=len(baselines))


def dotted_sheet(path, aspect):
    """Read only the printed horizontal geometry, never score the template's hand."""
    with Image.open(path) as im:
        a = displayed_pixels(im)
        ink = ink_mask(a, "dotted")
        located = locate(ink)
        _, traces, pitch = located
        h, w = ink.shape
        geometry = grid_from_rules(np.median(traces,axis=1),pitch,h,w,aspect)
        guide = {}
        for _ in ruled_rows(ink,True,guide,located=located):
            pass
        geometry["dot"] = guide.get("dot_from_base")
        geometry["double_borders"] = guide.get("double_borders", [])
        return geometry


def paper_checks(initial, guide):
    """Ask for visual confirmation only when there is a basis for comparison."""
    layout = initial.get("layout", {})
    expected = layout.get("double_borders", [])
    dots = layout.get("first_pairs_pct") or initial.get("paper_guide", {}).get("dot_from_base")
    questions = []
    if dots and "dot_from_base" not in guide:
        questions.append("原样有上点下实，本稿未能确认成对横线。核对页内首、中、末三行的点线和连续实线。")
    for key, label in (("top","页眉"), ("bottom","页脚")):
        if key in expected and key not in guide.get("double_borders", []):
            questions.append(f"底纸{label}有两根分开的横线，本稿未辨出。放大核对是否合并、缺失或被裁掉。")
    return questions


def grid_check(layout, guide, text=""):
    """Distinguish a change in printed capacity from ink on a planned break.
    No assumption that prose must wrap the same way as the input file.
    """
    ys=guide.get("grid_pct")
    if (not layout or not ys or "warning" in guide or not layout.get("template_rules")
            or not layout.get("first_pairs_pct") or layout.get("pages")!=1
            or not {"top","bottom"} <= set(layout.get("double_borders",[]))):
        return None
    # A square reframe can have a different capacity from the portrait original.
    slots=layout["capacity"]
    rows=text.strip().splitlines()
    breaks=[]
    if rows and abs(layout["first_pct"]+(len(rows)-1)*layout["pitch_pct"]
                    -layout["last_written_pct"]) < .15*layout["pitch_pct"]:
        written=set(guide.get("written_pct",[]))
        breaks=[dict(slot=i, y_pct=y) for i,(line,y) in enumerate(zip(rows,ys),1)
                if not line.strip() and y in written]
    if len(ys)==slots and not breaks:
        return None
    result=dict(planned=slots, observed=len(ys))
    if breaks:
        result["ink_on_breaks"]=breaks
    result["note"]=("从页眉下第一格起数。先对照整页格数，再看计划空行上是否写了字。"
                    "排除透视、分式、穿线和主动换行。只提示复看，不计分。")
    return result


def focus_check(reference, observed):
    """Compare only locations where both pages have enough dark edges."""
    if not observed:
        return None
    result = dict(observed=observed, note="依次为上、中、下段的边缘反差。受墨色、分辨率和对焦影响，只用于复看。")
    if reference is None:
        return result
    result["reference"] = reference
    differences = [(i, x-y) for i, (x, y) in enumerate(zip(observed, reference))
                   if x is not None and y is not None]
    if not differences:
        result["check"] = "两图缺少可比较区域，目视核对。"
        return result
    index, delta = max(differences, key=lambda pair: abs(pair[1]))
    if abs(delta) >= .10:
        where = ("上", "中", "下")[index]
        kind = "偏锐或墨色偏深" if delta > 0 else "偏柔或墨色偏淡"
        result["check"] = f"先看{where}段是否{kind}。再比同类小字和划痕，勿凭数值反复模糊。"
    return result


def focus_repair(photo, visual_score):
    """Require both a visual concern and two bands agreeing before intervening."""
    if not photo or "reference" not in photo or visual_score is None or visual_score>3:
        return None
    differences = [x-y for x,y in zip(photo["observed"],photo["reference"])
                   if x is not None and y is not None]
    if sum(x>=.10 for x in differences)>=2:
        return "若笔宽和纸色相近且目视偏锐，锁住全部笔形、位置和划痕，在正确稿上统一轻柔化。先看角标、细横和留白。"
    if sum(x<=-.10 for x in differences)>=2:
        return "若目视也比参照模糊，回看最近的清晰正确稿。保留细笔、负号和小字，减少柔化，避免锐化描边。"
    return None


def effective_lines(lines):
    spans = [row[3][3] for row in lines if len(row)>3 and row[3] is not None]
    if len(spans) < 5:
        return None
    return round(float(sum(spans)), 2)


def mark_counts(value):
    """An integer counts all sites. A triple fixes digits, Han characters and symbols."""
    if value is None:
        return None, None
    value = str(value)
    require(re.fullmatch(r"[0-9]+(?:/[0-9]+/[0-9]+)?", value),
            "改笔填非负总处数，或按数字/汉字/符号填三项，如 1/1/1")
    counts = list(map(int, value.split("/")))
    return sum(counts), counts if len(counts)==3 else None


def mark_plan(sample_marks, source_lengths, written_lines):
    """A suggestion for preset S. Measurement gaps must not turn into zero marks."""
    require(type(sample_marks) is int and sample_marks >= 0, "实际划改处数必须为非负整数")
    require(written_lines is not None and math.isfinite(written_lines) and written_lines>0,
            "用 --sample-marks 时还需 --written-lines 提供预计等效实写行数")
    require(source_lengths and all(x is not None and x>0 for x in source_lengths),
            "有原图不能估算整行长度，请目视估算实际书写量，不自动推断零处")
    lines = sum(source_lengths)
    return dict(sample_marks=sample_marks, reference_lines=round(lines,2), written_lines=written_lines,
                suggested=math.floor(sample_marks*written_lines/lines + .5),
                note="按可测行起止跨度折算，需看空白、分式和漏检。这里按处计，不能把一处扩成一组。")


def examples(rows, median_values):
    """Find a representative long line and a compact one, not the extremes."""
    eligible = [(i, r) for i, page in rows for r in page if r[1]>=7]
    if not eligible:
        return None
    def distance(line, target_gap):
        v = line[2]
        return sum(abs(v[k]/goal-1) for k,goal in
                   ((1,median_values[1]), (2,median_values[2]), (3,target_gap)))
    def location(i, r):
        return dict(reference=i, y_pct=round(float(r[0])*100,1),
                    ink_pitch=round(float(r[2][1]),3), gap_fraction=round(float(r[2][3]),3))
    i, r = min(eligible, key=lambda x: distance(x[1],median_values[3]))
    result = dict(typical=location(i,r), note="按原图编号和距图顶的百分比找相似字串。仅提示位置，内容不相近时另选。")
    compact = [(j,s) for j,s in eligible if .6*median_values[3]<=s[2][3]<.95*r[2][3]]
    if compact:
        result["close"] = location(*min(compact, key=lambda x:distance(x[1],median_values[3]*.8)))
    return result


def run_width(guide):
    values = guide.get("runs", [])
    if len(values)>=5 and "warning" not in guide:
        return round(float(median(values)),4)
    return None


def layout_check(layout, guide):
    """Use observed baselines, not the number of detected rows, to check margins."""
    if not layout or not guide.get("written_pct") or "warning" in guide:
        return None
    first, last = min(guide["written_pct"]), max(guide["written_pct"])
    result = dict(first_observed=first, last_observed=last,
                  planned=[layout["first_pct"],layout["last_written_pct"]])
    edges = [y for y in guide.get("sparse_rows_pct", []) if y < first or y > last]
    if edges:
        result["edge_candidates_pct"] = edges
        result["edge_note"] = ("可测行范围外还有墨迹，按距图顶百分比核对短式、题号或划改。"
                               "空隙不足，不计疏密。请目视确定真正的首末行。")
    if "print_only_footer_pct" in guide:
        result["print_only_footer_pct"] = guide["print_only_footer_pct"]
        result["footer_note"] = "末格只检测到印刷线附近的墨迹，未计入疏密。请目视核实该格是否有字。"
    pitch = layout["pitch_pct"]
    if abs(first-layout["first_pct"]) > pitch*.5 or abs(last-layout["last_written_pct"]) > pitch*.5:
        result["check"] = "可测首末行与预排相差超过半格。复看页眉、短行、末行及留白，先排除漏检和主动换行。"
    return result


def line_tip(guide, band, measured):
    """Bound a correction to ONE representative line. Preserve long pauses."""
    if not band or not measured or "warning" in guide:
        return None
    lower, upper = band[0][3], band[1][3]
    fraction = measured[-1]
    # A band is measured on page medians, not a rule for every line.
    if not 0 < lower <= upper < 1 or lower-.015 <= fraction <= upper+.015:
        return None
    edge = upper if fraction>upper else lower
    options = []
    for y, end, occupied, gaps, height, width in guide.get("ink_spans", []):
        ratio = gaps/(occupied+gaps)
        if (ratio-edge)*(fraction-edge) <= 0 or abs(ratio-fraction)>.065:
            continue
        delta = occupied*edge/(1-edge)-gaps
        # Stop at one ink height per pass. No instruction to rescale a line.
        if abs(delta)<.25*height:
            continue
        delta = max(-height, min(height, delta))
        goal = end+100*delta/width
        if goal>88.5:
            continue
        options.append((abs(ratio-fraction),y,end,goal,delta/height))
    if not options:
        return None
    _, y, end, goal, amount = min(options)
    return dict(y_pct=round(y,1), end_pct=round(end,1), try_end_pct=round(goal,1),
                shift_ink_height=round(amount,2),
                check="只在同一行内容、字号、起笔和段间停顿都不变时试用。横向位置从图左量，先排除分式或删改。只动短缝，最多挪一个字身高度，别整行缩放。")


def unruled_comparison(samples, draft=None):
    """A separate display only. Do not manufacture missing gap scores."""
    samples = [item for item in samples if item]
    if not samples:
        return None
    med = {}
    for key in sorted({k for s in samples for k in s["values"]}):
        values = [s["values"][key] for s in samples if key in s["values"]]
        if len(values)*2 >= len(samples):
            med[key] = round(float(median(values)),4)
    result = dict(samples=len(samples), median=med,
                  note="仅作无格正文行的目视提示。墨段可能跨字或只是一笔。宽空隙不一定是词界。不可替代疏密分。")
    if not draft:
        return result
    result["observed"]=draft
    diff = {k:round(100*(v/med[k]-1),1) for k,v in draft["values"].items() if med.get(k)}
    result["delta_pct"] = diff
    hints = []
    if abs(diff.get("stroke_pitch",0))>20:
        hints.append("先比同一个字的竖笔与对焦，过粗可能令相邻两字在投影里连成一段。")
    if diff.get("run_pitch",0)>25:
        hints.append("连续有墨的段偏长。看同一串的抬笔处，小缝是否已消失。别一并拉开词间距。")
    elif diff.get("run_pitch",0)<-25:
        hints.append("连续有墨的段偏短。先找本该相连的收笔与起笔，排除断墨和分离偏旁。")
    if abs(diff.get("wide_gap_pitch",0))>20:
        direction = "偏宽" if diff["wide_gap_pitch"]>0 else "偏窄"
        hints.append(f"较大空隙{direction}。单独看词间和短语间的停顿，避免类推到字内。")
    if abs(diff.get("pitch_width",0))>15:
        hints.append("行距有变化。先复看长竖笔、段落和分行，不能把短段拉满纸。")
    if hints:
        result["hints"]=hints
    return result


def stem_check(samples, draft):
    """Find a large change worth checking by eye. Never prescribe a target angle."""
    reliable = [item for item in samples if item]
    if not draft or not reliable or 2*len(reliable) < len(samples):
        return None
    values = [item["deg"] for item in reliable]
    center = median(values)
    spread = median(abs(v-center) for v in values)
    if spread > 4 or max(values)-min(values) > 15:
        return None
    delta = draft["deg"]-center
    limit = max(9., 3*spread, 3*draft["mad"], 3*median(i["mad"] for i in reliable))
    if abs(delta) < limit:
        return None
    side = "偏右" if delta>0 else "偏左"
    return dict(samples=len(values), reference_deg=round(center,1),
                observed_deg=draft["deg"], lines=draft["lines"],
                check=f"近竖向墨迹的上端相对原样{side}。先排除相机角度、弯行和公式占比。"
                      "只核对两个相同字的长竖起止点。目视一致就保留，不强化倾斜，不转整页。")


def add_diagnostics(result, job, pages, folder):
    """Report selected-page evidence separately from the latest attempt."""
    initial = job.get("initial", {})
    best = job["rounds"][result["best"]-1]
    guide = pages.guides[folder/best["file"]]
    if guide.get("stems") and not guide.get("warning"):
        source = [pages.guides[folder/p].get("stems") for p in job["references"]]
        note = stem_check(source, guide["stems"])
        if note:
            result["stem_check"] = note
    if guide.get("unruled"):
        pages_in = [pages.guides[folder/p].get("unruled") for p in job["references"]]
        cues = unruled_comparison(pages_in,guide["unruled"])
        if cues:
            result["unruled"]=cues
    photo = focus_check(initial.get("softness"),guide.get("edge"))
    if photo and "softness" in initial:
        result["focus"] = photo
        change = focus_repair(photo, best["visual"][3][1])
        if change and result["action"]=="revise" and not result.get("stale"):
            # Edge contrast is a diagnostic, not an alternative ranking of
            # losses. Softening before a shape/spacing edit can bury mistakes.
            if result.get("category")=="成像":
                result["change"] = change
            else:
                photo["deferred"] = "本稿先修所列主项，下一稿再对照原样检查清晰度。"
    layout = layout_check(initial.get("layout"),guide)
    if layout:
        result["placement"] = layout
    reference = initial.get("run_width")
    width = run_width(guide)
    selected = result["history"][result["best"]-1]
    tip = line_tip(guide, initial.get("band"), selected.get("spacing", {}).get("values"))
    if tip:
        result["line_tip"] = tip
    current = selected.get("spacing", selected.get("trend_only", {})).get("delta_pct", [])
    if width and reference and current:
        cue = dict(reference=reference, observed=width,
                   note="连续有墨列的中位宽度除以格距，可能合并连笔或拆开偏旁，不是单字宽度。")
        band = initial.get("band")
        values = selected.get("spacing", {}).get("values")
        if (band and values and mixed_gaps(values, *band)) or (current[3]*current[2]<0 and min(abs(current[3]),abs(current[2]))>10):
            cue["check"] = "短缝统计方向相反。先看相近行的笔宽及墨段是否相连，别用一个字距调整全页。"
        elif current[3] > 10 or (current[2] > 15 and current[3]>=0):
            if width < .9*reference:
                cue["check"] = "墨段已经偏窄，别继续写瘦。保留字身宽高，在原样找一处相连的收笔和起笔。"
            else:
                cue["check"] = "先对照同一短串两端。让下一笔紧接上一笔，省掉式内装饰空格，保留笔宽和负号。"
            if result["action"]=="revise" and result.get("category") in {"字形","疏密"}:
                cue["protect"] = "缩紧后空出的地方留在行尾，复查字脚和小数点。"
        result["ink_runs"] = cue
