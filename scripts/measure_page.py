"""Read-only spacing diagnostics for ruled and plain pages. Pillow + numpy."""
from pathlib import Path
import argparse
from hashlib import sha256
import numpy as np
from PIL import Image

PLAIN_PAPERS = ('plain', 'plain-blue')
LIGHT_PAPERS = ('ruled-light', 'ruled-shade')
PAPERS = ('dotted', 'ruled', *LIGHT_PAPERS, *PLAIN_PAPERS)


def displayed_pixels(im):
    """Read in EXIF display order. Keep the photo untouched."""
    orientation = im.getexif().get(274, 1)
    if im.mode not in ('RGB','RGBA','L') or min(im.size)<400:
        raise ValueError('need RGB or L page, at least 400 px each side')
    data = np.asarray(im)
    if orientation in (0, 1):
        return data
    if orientation not in range(2, 9):
        raise ValueError('invalid EXIF orientation')
    if orientation >= 5:
        data = data.swapaxes(0, 1)
    if orientation in (3, 4, 7, 8):
        data = data[::-1]
    if orientation in (2, 3, 6, 7):
        data = data[:, ::-1]
    return data


def pixel_digest(data):
    """Canonicalize lossless channel changes, without a fuzzy match."""
    if data.ndim == 3 and data.shape[2] == 4 and np.all(data[:, :, 3] == 255):
        data = data[:, :, :3]
    if (data.ndim == 3 and data.shape[2] == 3
            and np.array_equal(data[:, :, 0], data[:, :, 1])
            and np.array_equal(data[:, :, 0], data[:, :, 2])):
        data = data[:, :, 0]
    key = sha256(str(data.shape).encode("ascii"))
    key.update(np.ascontiguousarray(data))
    return key.hexdigest()


def edge_readings(data):
    """Relative edge contrast at 1/900 of frame width. Not a blur score."""
    gray = data[:, :, 1] if data.ndim == 3 else data
    h, w = gray.shape
    if w < 800:
        return [None]*3
    pad, scale = int(.115*w), w/900
    readings = []
    for band in np.array_split(gray[int(.155*h):int(.92*h), pad:-pad], 3):
        white = float(np.median(band[::6, ::5]))
        g = band[::max(1,h//1200)]
        ink = g < .71*white
        rows, cols = np.nonzero(ink[:,1:] ^ ink[:,:-1])
        # Horizontal crossings reduce the influence of horizontal rules.
        good = (cols>3*scale+1) & (cols<g.shape[1]-3*scale-2)
        rows, cols = rows[good], cols[good]
        if white < 60 or len(rows) < 100 or len(rows) > .2*g.size:
            readings.append(None)
            continue
        def value(offset):
            x = cols + .5 + scale*offset
            i = x.astype(int)
            return (1-(x-i))*g[rows,i] + (x-i)*g[rows,i+1]
        left, right = value(-.5), value(.5)
        delta = left-right
        stroke = ((np.minimum(left,right) < .60*white) &
                  (np.maximum(left,right) > .72*white) &
                  ((value(-1.3)-value(1.3))*np.sign(delta) > .30*white))
        if stroke.sum()<100 or len(np.unique(rows[stroke])) < .11*len(g):
            readings.append(None)
        else:
            readings.append(round(float(np.percentile(abs(delta[stroke])/white, 75)), 3))
    return readings


def ink_mask(data, paper, guide=None):
    """Measure only. Blue is an explicit reviewer choice, never a colour guess."""
    if paper not in PAPERS:
        raise ValueError('unknown paper')
    if paper == 'ruled-shade':
        return shade_masks(data,guide)[0]
    gray = data[:, :, 1] if data.ndim == 3 else data
    threshold = .76 * float(np.median(gray[::12, ::12]))
    ink = gray < threshold
    if paper == 'plain-blue':
        if data.ndim != 3 or not ink.any():
            raise ValueError('need visible blue body text in a colour photo')
        blue = ink & ((data[:, :, 2].astype(np.int16) - data[:, :, 0]) > 38)
        share = float(blue.sum() / ink.sum())
        if guide is not None:
            guide["blue_share"] = round(share, 3)
        if share <= .5:
            raise ValueError('not enough blue body text')
        ink = blue
    return ink

def runs(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)

def locate(ink):
    h,w = ink.shape
    xs = np.linspace(.115*w,.885*w,33).astype(int)
    panel = np.array([ink[:,a:b].mean(1) for a,b in zip(xs,xs[1:])])
    mid = len(panel)//2
    # Test continuity across the whole page before suppressing nearby peaks:
    # a dotted guide or a fraction bar may be dark at the centre only.
    profile=panel[mid-1:mid+2].max(0)
    peaks=[]
    for y in np.argsort(-profile):
        if profile[y]<.43: break
        if .04*h<y<.975*h and all(abs(y-p)>.007*w for p in peaks):
            peaks.append(int(y))
    pitch=.06*w
    def peak(row,guess,r):
        a,b = max(0,int(guess-r)),min(h,int(guess+r)+1)
        idx=np.arange(a,b)
        return int(idx[np.argmax(row[a:b]-.27*abs(idx-guess)/r)])
    traces=[]
    for y in sorted(peaks):
        points=np.zeros(len(panel),int)
        points[mid]=peak(panel[mid],y,.14*pitch)
        for direction in [-1,1]:
            prev=points[mid]
            for j in range(mid+direction, len(panel) if direction==1 else -1,direction):
                prev=peak(panel[j],prev,.10*pitch)
                points[j]=prev
        coverage=[]
        for j,y0 in enumerate(points):
            delta=max(1,round(.0018*w))
            coverage.append(ink[max(0,y0-delta):y0+delta+1,xs[j]:xs[j+1]].any(axis=0).mean())
        if np.median(coverage)>.83 and np.mean(np.array(coverage)>.73)>.63:
            traces.append((np.mean(coverage),points))
    chosen=[]
    for score,points in sorted(traces,key=lambda item:-item[0]):
        if all(abs(np.median(points-p))>.021*w for p in chosen):
            chosen.append(points)
    chosen.sort(key=np.median)
    if len(chosen)<4: raise ValueError('too few continuous horizontal rules')
    ds=np.diff(np.median(chosen,axis=1))
    ds=ds[(ds>.024*w)&(ds<.125*w)]
    if len(ds)<3: raise ValueError('no stable line pitch')
    pitch=float(np.median(ds))
    return xs,np.array(chosen),pitch

def plain_rows(ink, *, with_x=False):
    # Estimate text rhythm independently in three strips. A scanner border
    # or a single tall title should not count as a line of prose.
    h,w=ink.shape
    bands=[]
    for l,r in ((.08,.36),(.36,.65),(.65,.92)):
        x,z=int(l*w),int(r*w)
        proj=ink[:,x:z].mean(1)
        sm=max(3,round(w*.008))
        v=np.convolve(np.minimum(proj,.35),np.ones(sm)/sm,'same')
        a,b=runs(v>max(.012,np.percentile(v,88)*.23))
        candidates=[(i,j) for i,j in zip(a,b) if .009*w<j-i<.105*w and i>.014*h and j<.99*h]
        centers=np.array([(i+j)/2 for i,j in candidates])
        d=np.diff(centers)
        d=d[(d>.020*w)&(d<.14*w)]
        if len(d)<3: continue
        p=float(np.median(d))
        for i,j in candidates:
            if .20*p<j-i<.98*p:
                bands.append(((i+j)/2,p,ink[i:j,x:z],x))
    if len(bands)<5: raise ValueError('few separated text lines')
    p=float(np.median([b[1] for b in bands]))
    seen=[]
    for c,step,mask,x in bands:
        if abs(step/p-1)>.25: continue
        if not any(abs(prev-c)<.5*p for prev in seen): seen.append(c)
        center=min(seen,key=lambda prev:abs(prev-c))
        yield (center,step,mask,x) if with_x else (center,step,mask)

def dotted_position(histograms):
    """Find a repeated guide between two solid lines, ignoring ordinary writing."""
    if len(histograms) < 4:
        return None
    profile = np.median(histograms, axis=0)
    index = int(np.argmax(profile[6:95])) + 6
    background = np.median(profile[10:90])
    if profile[index] < max(.32, 2.4*background, background+.25):
        return None
    return index/100


def double_borders(ink, xs, lines, pitch):
    """Look for two separated peaks across most strips, not one thick stroke."""
    radius = max(3, round(.145*pitch))
    borders = []
    for name, trace in (("top", lines[0]), ("bottom", lines[-1])):
        hits = 0
        for y, left, right in zip(trace, xs, xs[1:]):
            strip = ink[max(0,y-radius):y+radius+1, left:right]
            peaks = strip.mean(axis=1) > .55
            if len(runs(peaks)[0]) >= 2:
                hits += 1
        if hits >= .65*len(trace):
            borders.append(name)
    return borders


def light_regular(lines, pitch):
    """Exclude both displaced baselines and locally stretched light cells."""
    centers = np.diff(np.median(lines, axis=1))
    local = np.median(np.diff(lines, axis=0), axis=1)
    return (np.abs(centers-pitch)<.10*pitch) & (np.abs(local-pitch)<.10*pitch)


def ruled_rows(ink,dotted,guide=None,located=None,*,light_print=None,origins=None):
    xs,lines,p=located if located is not None else locate(ink)
    borders = double_borders(ink, xs, lines, p) if dotted else []
    if dotted and guide is not None:
        guide["double_borders"] = borders
    bands = []
    histograms = []
    keep = light_regular(lines, p) if light_print is not None else None
    for i,(top,base) in enumerate(zip(lines,lines[1:])):
        # A double header can leave the lower red rule inside the text band.
        # Omit the full irregular cell from both guide detection and scoring.
        if keep is not None and not keep[i]:
            continue
        pitch=float(np.median(base-top))
        if not .78*p<pitch<1.23*p: continue
        ref=np.interp(np.arange(xs[0],xs[-1]),(xs[:-1]+xs[1:])/2,base)
        yy=np.arange(max(0,int(np.min(base)-pitch)), min(ink.shape[0],int(np.max(base)+pitch*.1)))
        if dotted or light_print is not None:
            printing=ink if dotted else light_print
            region=printing[yy,xs[0]:xs[-1]]
            width=region.shape[1]
            if light_print is not None:
                # Check for intermediate printing in the gaps between letters.
                # Dense text sharing a baseline can otherwise look like a guide.
                relative=(ref[None,:]-yy[:,None])/pitch
                region=region & (relative>.08) & (relative<.91)
                gaps=region.sum(axis=0)<=max(2,.14*pitch)
                width=max(gaps.sum(),.35*width)
                region=region & gaps
            r,c=np.nonzero(region)
            bins=np.clip(np.rint(100*((ref[c]-yy[r])/pitch)).astype(int),0,100)
            counts=np.bincount(bins,minlength=101)
            histograms.append(np.convolve(counts,np.ones(5),'same')/width)
        # Keep the baseline coordinates, not a floating-point copy of the page.
        bands.append((float(np.median(base)),pitch,yy,ref))
    dot = dotted_position(histograms)
    if light_print is not None and dot is not None:
        raise ValueError('check contrast: repeated internal guides on light paper')
    if guide is not None and dotted:
        guide["checked_intervals"] = len(histograms)
        if dot is not None:
            guide["dot_from_base"] = dot
            # A full grid needs both printed edges and no split/missing
            # intervals. A count of usable text rows cannot tell us this.
            if ({"top","bottom"} <= set(borders) and len(bands)==len(lines)-1
                    and all(abs(step/p-1)<.18 for _,step,_,_ in bands)):
                guide["grid_pct"] = [round(100*base/ink.shape[0],2) for base,_,_,_ in bands]
    # Retain the standard mask for small fluctuations in the detected peak.
    offset = dot if dot is not None and abs(dot-.66)>.07 else .66
    for base,pitch,yy,ref in bands:
        rel=(ref[None,:]-yy[:,None])/pitch
        region=ink[yy,xs[0]:xs[-1]]
        select=(rel>.045)&(rel<.91)
        if dotted: select &= abs(rel-offset)>.050
        mask = region & select
        # If locate() followed the upper of two header rules, a sliver of
        # the other can combine with the dots to mimic hundreds of gaps.
        if (dotted and "top" in borders and base == float(np.median(lines[1]))
                and (mask & (rel>=.84)).any(axis=0).mean() >= .8):
            mask &= rel < .84
        # A second solid at the foot and a displaced dot row can look like a
        # full line of tall ink. Keep all real writing on the last double rule.
        if (dotted and dot is not None and "bottom" in borders
                and base == float(np.median(lines[-1]))
                and (mask & (rel < .16)).any(axis=0).mean() >= .8
                and not (mask & (rel >= .16) & (abs(rel-offset) > .16)).any()):
            if guide is not None:
                guide["print_only_footer_pct"] = round(100*base/ink.shape[0],2)
            mask.fill(False)
        if origins is not None:
            origins[base]=int(yy[0])
        yield base,pitch,(mask,rel)
    if dotted and dot is None:
        if guide is not None:
            guide["warning"] = "没有稳定测到成对的上点线和下实线。先看每行字脚下是否有连续横线，排除淡印、漏检或误选纸型。"
        raise ValueError("dotted guide not confirmed")
    if dot is not None and (dot < .16 or dot > .84):
        if guide is not None:
            guide["warning"] = "点线过于靠近相邻实线，可能混入墨迹统计。先核实纸样的点线位置，不据此修改字距。"
        raise ValueError('dotted guide too close to a solid line for reliable spacing')

def line_profile(mask, rel, y):
    """Aggregate ink counts in narrow bands. No pixels saved or changed."""
    row, col = np.nonzero(mask)
    bins = 96
    if not len(col) or len(col) < .24 * mask.shape[0] ** 2:
        return None
    if rel is not None:
        band = np.minimum(3, (rel[row, col] * 4.7).astype(int))
    else:
        band = row * 4 // mask.shape[0]
    cells = band * bins + col * bins // mask.shape[1]
    hist = np.bincount(cells, minlength=4*bins).reshape(4, bins)
    if np.count_nonzero(hist.sum(0)) < .29 * bins:
        return None
    return y, np.sqrt(hist)


def overlap_lines(candidate, source):
    """Conservative warning for two or more distinctive lines in one source.

    This is a review prompt only. Never score handwriting similarity with it.
    """
    if min(len(candidate), len(source)) < 2:
        return []
    def centered(a):
        a = a - a.mean(axis=-1, keepdims=True)
        return a.reshape(len(a), -1) / np.maximum(
            np.linalg.norm(a, axis=(1, 2))[:, None], 1e-9)
    a = np.stack([v for _, v in candidate])
    b = np.stack([v for _, v in source])
    width = a.shape[-1]
    score = np.zeros((len(a), len(b)))
    for dx in range(-2, 3):
        left = centered(a[:, :, max(dx, 0):min(width, width + dx)])
        right = centered(b[:, :, max(-dx, 0):min(width, width - dx)])
        score = np.maximum(score, left @ right.T)
    pairs = sorted(((score[i,j],i,j) for i,j in zip(*np.where(score >= .86))),
                   reverse=True)
    found, used_a, used_b = [], set(), set()
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        found.append({"draft_y_pct":round(100*candidate[i][0],1),
                      "source_y_pct":round(100*source[j][0],1)})
    return sorted(found,key=lambda v:v["draft_y_pct"]) if len(found)>=2 else []


def page_pattern(ink):
    """In-memory spatial evidence for rescans. Downweight page edges and rules."""
    h,w = ink.shape
    r,c = np.arange(136)*h//135, np.arange(96)*w//95
    grid = np.add.reduceat(ink, r[:-1], axis=0, dtype=np.int32)
    grid = np.add.reduceat(grid, c[:-1], axis=1)
    area = np.diff(r)[:, None] * np.diff(c)[None, :]
    field = np.sqrt(grid/area)[7:-7, 7:-7]
    field -= field.mean(axis=1, keepdims=True)
    field -= field.mean(axis=0, keepdims=True)
    return w/h, field.astype(np.float32) / max(float(np.sqrt((field*field).sum())),1e-7)


def possible_copy(pattern, profiles, known):
    """Identify near-coincident whole pages, never score writer similarity."""
    if pattern is None or not profiles or len(profiles)<2:
        return None
    aspect, field = pattern
    for tag, other, lines in known:
        if other is None or not lines or len(lines)<2:
            continue
        ratio, prior = other
        if abs(aspect-ratio) > .018*min(aspect,ratio) or np.sum(field*prior)<.88:
            continue
        matches = [v["draft_y_pct"] for v in overlap_lines(profiles, lines)
                   if abs(v["draft_y_pct"]-v["source_y_pct"])<.7]
        if len(matches)>=2:
            return dict(matches=tag, rows_pct=matches[:5])
    return None


def stroke_ratio(mask, pitch):
    """Average run length relative to line pitch, not a physical pen width."""
    horizontal = mask[:,0].sum() + np.sum(mask[:,1:] & ~mask[:,:-1])
    vertical = mask[0,:].sum() + np.sum(mask[1:,:] & ~mask[:-1,:])
    return 2 * mask.sum() / (horizontal + vertical) / pitch


def ink_span(mask, pitch, marks, start, end):
    """Rule-relative cues for comparison only, not a physical pen measurement."""
    thickness = stroke_ratio(mask,pitch)
    return [thickness, np.percentile(marks,10), start[0]/len(mask[0]),
            (end[-1]-start[0])/len(mask[0])]


def unruled_summary(panels, shape):
    """Auxiliary row medians. Joined script can have very few short gaps."""
    height,width=shape
    rows,wide=[],[]
    for center,parts in sorted(panels.items()):
        pitch,body,stroke=np.median([q[:3] for q in parts], axis=0)
        lengths=np.concatenate([q[3] for q in parts])
        visible=lengths[(lengths>=.04)&(lengths<3)]
        if len(visible)<3:
            continue
        gaps=np.concatenate([q[4] for q in parts])
        pauses=gaps[(gaps>=.28)&(gaps<=1.4)]
        if len(pauses)>=2:
            wide.append(float(np.median(pauses)))
        spaces=gaps[(gaps>=.018)&(gaps<=1.4)].sum()
        # Gaps at panel boundaries are unknown and must not be invented.
        span=(max(q[6] for q in parts)-min(q[5] for q in parts))/(.84*width)
        rows.append((center/height,pitch/width,body,stroke,np.median(visible),
                     spaces/(spaces+lengths.sum()),min(1.,span)))
    if len(rows)<5:
        return None
    fields=("pitch_width","ink_pitch","stroke_pitch","run_pitch","space_share")
    summary=dict(zip(fields,np.median(np.array(rows)[:,1:6],axis=0).round(4).tolist()))
    if len(wide)>=5:
        summary["wide_gap_pitch"]=round(float(np.median(wide)),4)
    return dict(lines=len(rows), first_center_pct=round(100*float(rows[0][0]),1),
                last_center_pct=round(100*float(rows[-1][0]),1),
                full_lines=round(float(sum(r[-1] for r in rows)),2), values=summary)


_ANGLES = np.arange(-32, 33, 2)
_SLOPES = np.tan(np.deg2rad(_ANGLES))


def stem_curve(mask, pitch):
    """Near-vertical evidence in image coordinates, positive if the top leans right."""
    dy = 2 * round(.095 * pitch)
    reach = int(np.ceil(.70 * dy))
    height, width = mask.shape
    if dy < 6 or height < 1.4*dy or width <= 2*reach or mask.sum() < .10*pitch*pitch:
        return None
    step = max(1, int(pitch/55))
    last = height-dy
    top = mask[:last:step, reach:-reach]
    mid = mask[dy//2:dy//2+last:step]
    end = mask[dy::step]

    def shift(offset):
        return slice(reach+offset, width-reach+offset)

    # Count aligned ink triplets. Average both middle pixels for odd offsets.
    counts = []
    offsets = np.arange(-reach, reach+1)
    for dx in offsets:
        pair = top & end[:, shift(-dx)]
        hits = np.count_nonzero(pair & mid[:, shift((-dx)//2)])
        if dx % 2:
            hits = .5*(hits + np.count_nonzero(pair & mid[:, shift((-dx)//2+1)]))
        counts.append(hits)
    if max(counts) < max(12, .025*pitch*pitch/step):
        return None
    return np.interp(_SLOPES, offsets/dy, counts)


def _stem_angle(curve):
    peak = int(np.argmax(curve))
    high, low = curve[peak], curve.min()
    if peak in (0, len(curve)-1) or high <= 0 or high-low < .22*high:
        return None
    weights = np.maximum(0, curve - (.68*high + .32*low))
    weights[abs(_ANGLES-_ANGLES[peak]) > 12] = 0
    return float(np.average(_ANGLES, weights=weights))


def stem_summary(bands):
    """Weight a line once, even when several strips contributed. Never score."""
    if len(bands) < 5:
        return None
    curves = np.array([v/v.max() for v in bands.values() if v.max() > 0])
    if len(curves) < 5:
        return None
    center = _stem_angle(curves.mean(axis=0))
    angles = [a for v in curves if (a := _stem_angle(v)) is not None]
    if center is None or len(angles) < max(5, .6*len(curves)):
        return None
    spread = float(np.median(abs(np.asarray(angles)-center)))
    if spread > 5:
        return None
    return dict(deg=round(center, 1), mad=round(spread, 1), lines=len(angles))


def light_mask(data):
    """Paper geometry only. This mask must never be used for handwriting."""
    gray=data[:,:,1] if data.ndim==3 else data
    return gray < .91*float(np.median(gray[::12,::12]))


def shade_masks(data, guide=None):
    """Measure broad shadows locally. Never save or modify the photograph."""
    gray=data[:,:,1] if data.ndim==3 else data
    h,w=gray.shape
    cols=16
    rows=max(2,round(cols*h/w))
    sx,sy=w/cols,h/rows
    depth=max(4,min(36,int(min(sx,sy))))
    ys=((np.arange(rows*depth)+.5)*sy/depth).astype(int)
    xs=((np.arange(cols*depth)+.5)*sx/depth).astype(int)
    samples=gray[np.ix_(ys,xs)].reshape(rows,depth,cols,depth)
    # The upper part of the brightness distribution is mostly paper.
    # The outside columns may contain a binding or desk.
    grid=np.percentile(samples,70,axis=(1,3))
    grid[:,0],grid[:,-1]=grid[:,1],grid[:,-2]
    if guide is not None:
        guide.setdefault("light_grid",{})["paper_levels"]=[
            round(float(x),1) for x in np.percentile(grid,[10,90])]
    xp=(np.arange(cols)+.5)*sx
    byrow=np.array([np.interp(np.arange(w),xp,row) for row in grid],np.float32)
    v=np.clip((np.arange(h)+.5)/sy-.5,0,rows-1)
    i=np.minimum(v.astype(int),rows-2)
    frac=(v-i).astype(np.float32)[:,None]
    ink,printing=np.empty_like(gray,bool),np.empty_like(gray,bool)
    for offset in range(0,h,256):
        part=slice(offset,offset+256)
        bg=byrow[i[part]]*(1-frac[part])+byrow[i[part]+1]*frac[part]
        ink[part]=gray[part]<.76*bg
        printing[part]=gray[part]<.91*bg
    return ink,printing


def light_levels(light, ink, info):
    """Fixed preselected method. No fallback or scoring both ways."""
    if not .002<light.mean()<.40:
        raise ValueError('check contrast: insufficient light paper area')
    levels=locate(light)
    _,lines,pitch=levels
    mid=np.median(lines,axis=1)
    regular=light_regular(lines, pitch)
    span=float((mid[-1]-mid[0])/ink.shape[0])
    info.update(intervals=len(regular), steady=int(regular.sum()), span_pct=round(100*span,1))
    if not regular.all():
        info["irregular_pct"]=[[round(100*float(v)/ink.shape[0],2) for v in mid[i:i+2]]
                               for i in np.flatnonzero(~regular)]
    if regular.sum()<12 or regular.mean()<.8 or span<.60:
        raise ValueError('too few regular intervals on light paper')
    try:
        _,old,base=locate(ink)
    except (ValueError,IndexError):
        # Pale lines may be invisible at the stricter body-ink threshold.
        return levels
    raw=np.median(old,axis=1)
    nearest=np.min(np.abs(mid[:,None]-raw),axis=0)
    matched=int(np.count_nonzero(nearest<.15*pitch))
    info.update(anchors=len(raw), aligned=matched)
    if abs(base/pitch-1)>.08 or matched<.75*len(raw):
        raise ValueError('no stable line pitch across light and dark rules')
    return levels


def faint_locations(data, ink, located, standard):
    """Look for additional rows without changing the ink mask or any score."""
    try:
        levels = locate(light_mask(data))
    except (ValueError, IndexError):
        return None
    _, new, pitch = levels
    mid = np.median(new,axis=1)
    def regular(y, step):
        return int(np.count_nonzero(np.abs(np.diff(y)/step-1)<.1))
    steady = regular(mid,pitch)
    if located is None:
        # A whole page of very pale printing has no dark anchors. Require
        # a long regular series, still only for visual inspection.
        if steady<12 or steady<.9*(len(mid)-1) or mid[-1]-mid[0]<.62*ink.shape[0]:
            return None
    else:
        _, old, base = located
        raw = np.median(old,axis=1)
        if (steady<8 or steady<.72*(len(mid)-1) or abs(base/pitch-1)>.08
                or steady<regular(raw,base)+3):
            return None
        closest = np.min(np.abs(mid[:,None]-raw),axis=0)
        if np.count_nonzero(closest<.12*pitch)<.75*len(raw):
            return None
    more = []
    try:
        _measure_ink(ink,'ruled',more,None,None,levels,screen_lines=True)
    except (ValueError, IndexError):
        return None
    if len(more)<max(5,len(standard)+2):
        return None
    extra = [round(100*y,1) for y,*_ in more if not any(
        abs(y-x)<.25*pitch/ink.shape[0] for x,*_ in standard)]
    if len(extra)>=2:
        return dict(standard_rows=len(standard) or None, candidate_rows=len(more), extra_y_pct=extra)
    return None


def measure(path,paper,details=None,profiles=None,guide=None):
    """Optionally collect row locations for human inspection, outside scoring."""
    with Image.open(path) as im:
        data=displayed_pixels(im)
        if guide is not None:
            guide["pixels"] = pixel_digest(data)
            if guide.get("want_edge"):
                guide["edge"] = edge_readings(data)
        if paper=='ruled-shade':
            ink,light=shade_masks(data,guide)
        else:
            ink=ink_mask(data, paper, guide)
    if not .002<ink.mean()<.40: raise ValueError('check contrast and background')
    if guide is not None and guide.get("want_pattern"):
        guide["pattern"] = page_pattern(ink)
    if paper in LIGHT_PAPERS:
        info=guide.setdefault("light_grid",{}) if guide is not None else {}
        if paper=='ruled-light':
            light=light_mask(data)
        rows=[]
        try:
            located=light_levels(light,ink,info)
            if paper=='ruled-shade':
                # A dense row of thick downstrokes on a high resolution
                # photograph can look like a second guide. Check the leading
                # edge of each vertical ink run only for the printed dots.
                light[1:] &= ~light[:-1]
            result=_measure_ink(ink,paper,rows,profiles,guide,located,
                                screen_lines=True,light_print=light)
        except (ValueError,IndexError):
            info["missing"]="横线定位或可测字行不足。核对纸型、阴影和隔行印刷，不能补分。"
            raise
        info["measured_y_pct"]=[round(y*100,2) for y,*_ in rows]
        if len(rows)<5:
            info["missing"]="不足五行，疏密缺测。"
        if details is not None:
            details.extend(rows)
        return result
    if paper=='ruled' and guide is not None and guide.get("check_faint"):
        located=None
        rows=[]
        try:
            located=locate(ink)
            result=_measure_ink(ink,paper,rows,profiles,guide,located)
        finally:
            # Preserve the original failure on a page with too few lines.
            cue=faint_locations(data,ink,located,rows)
            if cue:
                guide["faint_rules"]=cue
        if details is not None:
            details.extend(rows)
        return result
    return _measure_ink(ink,paper,details,profiles,guide,None)


def thin_rule_fragment(mask, pitch, start, end, marks=None):
    """A broken box or graph axis can span several gaps at a slant.
    Check column thickness as well as length so a line of writing inside a
    box is still available for visual inspection.
    """
    if not len(start):
        return False
    if np.max(end-start)<=1.2*pitch:
        # A very faint broken edge may only show short pieces. Require
        # concentration along a single horizontal trace as well as thin ink.
        if marks is None or not len(marks) or np.mean(abs(marks-np.median(marks))<.09)<=.80:
            return False
    counts=mask.sum(axis=0)
    return bool(counts.any() and np.percentile(counts[counts>0],90)<.11*pitch)


def _measure_ink(ink,paper,details,profiles,guide,located,*,screen_lines=False,light_print=None):
    plain=paper in PLAIN_PAPERS
    left = int(.115*ink.shape[1])  # same sampling strip as locate()
    groups,panels,stems={},{},{}
    ink_centers, cues = {}, {}
    origins = {} if light_print is not None and guide is not None else None
    physical = {}
    bands=plain_rows(ink,with_x=True) if plain else ruled_rows(
        ink,paper=='dotted',guide,located,light_print=light_print,origins=origins)
    previous_low=None
    for center,pitch,obj,*x in bands:
        if profiles is not None and not plain:
            mask, rel = obj
            profile = line_profile(mask, rel, (center-.36*pitch)/ink.shape[0])
            if profile is not None:
                profiles.append(profile)
        if plain:
            mask=obj
            marks=np.nonzero(mask)[0]/pitch
        else:
            mask,rel=obj
            marks=rel[mask]
        if guide is not None:
            curve = stem_curve(mask, pitch)
            if curve is not None:
                stems[center] = stems.get(center, 0) + curve
        active=mask.sum(0)>=max(2,.029*pitch)
        if active.mean()<.06: continue
        start,end=runs(active)
        if screen_lines and (thin_rule_fragment(mask,pitch,start,end,marks)
                             or (light_print is not None and np.max(end-start)>2.4*pitch)):
            if light_print is not None and guide is not None:
                y=(center-float(np.median(marks))*pitch)/ink.shape[0]
                guide["light_grid"].setdefault("skipped_y_pct",[]).append(round(100*y,2))
            continue
        gaps=start[1:]-end[:-1]
        if plain and guide is not None and active.mean()>=.08:
            body=float(np.percentile(marks,97)-np.percentile(marks,3))
            if .19<body<1:
                panels.setdefault(center,[]).append((pitch,body,stroke_ratio(mask,pitch),
                    (end-start)/pitch,gaps/pitch,x[0]+start[0],x[0]+end[-1]))
        local=gaps[(gaps>=.018*pitch)&(gaps<(.28 if plain else .45)*pitch)]
        if len(local)<(1 if plain else 3):
            # A short fraction may leave only one or two gaps. Flag the
            # baseline for visual inspection without admitting a spacing row.
            if not plain and guide is not None and len(local)>0:
                core = mask & (rel>.15) & (rel<.54)
                if (np.count_nonzero(core.sum(0)>=max(2,.029*pitch)) >= .30*pitch
                        and np.percentile(marks,97)-np.percentile(marks,3) >= .22):
                    guide.setdefault("sparse_rows_pct", []).append(round(100*float(center)/ink.shape[0],2))
            continue
        height=float(np.percentile(marks,97)-np.percentile(marks,3))
        if height<.22: continue
        if paper=='ruled-shade':
            body_center=float(np.median(marks))
            if (previous_low is not None and 0<center-previous_low<1.23*pitch
                    and body_center>.65 and np.mean((marks>.20)&(marks<.60))<.40):
                # Often the bottom half of a fraction in the preceding row.
                if guide is not None:
                    y=origins[center]+float(np.median(np.nonzero(mask)[0]))
                    guide["light_grid"].setdefault("high_y_pct",[]).append(round(100*y/ink.shape[0],2))
                continue
            previous_low=center if body_center<.45 else None
        groups.setdefault(center,[]).append((pitch,height,local,active.sum()))
        if details is not None:
            # Point at ink, not an empty baseline when a fraction crosses a rule.
            y = center if plain else center - float(np.median(marks))*pitch
            ink_centers.setdefault(center, []).append(y)
            if origins is not None:
                # A short line at a curved edge may sit far from the height
                # of the central rule. Keep both coordinates for a visual check.
                physical[center]=origins[center]+float(np.median(np.nonzero(mask)[0]))
            if not plain:
                cues[center] = ink_span(mask, pitch, marks, start, end)
                if guide is not None:
                    guide.setdefault("written_pct", []).append(round(100*float(center)/ink.shape[0],2))
                    if len(local)>=7 and .25<height<.73 and end[-1]<len(active)-2:
                        # Only a cue for rewriting this same line. Do not move
                        # word breaks, indentation, margins or the actual ink.
                        guide.setdefault("ink_spans", []).append(
                            (100*float(y)/ink.shape[0], 100*(left+int(end[-1]))/ink.shape[1],
                             int(active.sum()), int(local.sum()), height*pitch, ink.shape[1]))
                    # Span of every contiguous inky run, not character width.
                    spans = (end-start)/pitch
                    spans = spans[(spans>=.04) & (spans<=1.4)]
                    if len(spans)>=4:
                        guide.setdefault("runs", []).append(float(np.median(spans)))
    if guide is not None:
        direction = stem_summary(stems)
        if direction:
            guide["stems"] = direction
    if plain and guide is not None:
        auxiliary=unruled_summary(panels,ink.shape)
        if auxiliary:
            guide["unruled"]=auxiliary
    if len(groups)<3: raise ValueError('insufficient written lines')
    rows=[]
    for center,parts in groups.items():
        pitch=np.median([v[0] for v in parts])
        if profiles is not None and plain:
            h,w = ink.shape
            band = ink[max(0,int(center-.42*pitch)):int(center+.42*pitch),
                       int(.08*w):int(.92*w)]
            profile = line_profile(band, None, center/h)
            if profile is not None:
                profiles.append(profile)
        height=np.median([v[1] for v in parts])
        local=np.concatenate([v[2] for v in parts])
        occupied=sum(v[3] for v in parts)
        if len(local)>=3:
            rows.append([pitch/ink.shape[1],height,np.median(local)/pitch/height,
                         local.sum()/(occupied+local.sum())])
            if details is not None:
                details.append((float(np.median(ink_centers[center])/ink.shape[0]),
                                len(local),rows[-1],cues.get(center)))
                if center in physical:
                    pct=round(100*physical[center]/ink.shape[0],2)
                    guide["light_grid"].setdefault("ink_y_pct",[]).append(pct)
    if len(rows)<3: raise ValueError('too few measurable gaps')
    return len(rows),np.median(rows,0)

def spacing(values, samples):
    """Only the four spacing measures are comparable across different texts."""
    if len(samples)<5:
        raise ValueError('need at least five valid reference pages')
    ref=np.sort(np.array(samples)[:,:4],axis=0)
    med=np.median(ref,axis=0)
    low,high=ref[1],ref[-2]
    outside=np.maximum(np.maximum(low-values[:4],values[:4]-high),0.)
    parts=np.array([8,4,4,9])*np.clip(1-outside/(.5*med),0,1)
    return parts,low,med,high


def reference_check(refs):
    """Hold out whole real pages in turn. Never use a generated test as a reference."""
    if len(refs)<6:
        raise ValueError('at least six different valid reference pages needed')
    return np.array([spacing(page,refs[:i]+refs[i+1:])[0].sum()
                     for i,page in enumerate(refs)])

def plan(median, count, start, aspect, end):
    """Map horizontal spacing measurements to vertical positions on a new page."""
    if count < 1 or not (0 <= start < end <= 100) or not (0 < aspect <= 10):
        raise ValueError("check rows, first/last available baseline and width/height")
    step=100*median[0]*aspect
    capacity=1+int(np.floor((end-start)/step+1e-8))
    pages=(count+capacity-1)//capacity
    last=start+(min(count,capacity)-1)*step
    return step,capacity,pages,last

def mixed_gaps(row, lo, hi):
    return bool((row[2]>hi[2] and row[3]<lo[3]) or (row[2]<lo[2] and row[3]>hi[3]))


def guidance(med, samples, obs, n, paper):
    # Prefer the observed range; avoid overreacting to single-page estimates.
    lo,hi=(spacing(obs,samples)[1::2] if len(samples)>=5 else (med*.85,med*1.15))
    outside=(obs-np.clip(obs,lo,hi))/med
    if n < 5:
        print('可用行较少，建议先目视检查分行和空隙，勿据此自动重写。')
        return
    if max(abs(outside)) < .05:
        print('未发现明显间距偏差，继续核对字形和内容。')
        return
    # Avoid changing multiple coupled dimensions in one iteration.
    priority=0 if abs(outside[0])>.10 else int(np.argmax(abs(outside)))
    if priority==0 and paper not in PLAIN_PAPERS:
        print('优先核查纸格、取景宽度和画幅。实线间距由印刷决定，不要挤压笔迹补偿。')
        return
    if priority in (2,3) and mixed_gaps(obs,lo,hi):
        print('短缝宽度与占比偏向相反。分开看连写、算式和短语停顿，先改目视确认的一处。')
        return
    tighten=bool(outside[priority]>0)
    pairs=[
        ('让书写行靠近，末行提前，保留下方空白','加大基线间隔，保持相同的字形和缩进'),
        ('减少正文占格高度，别撑满横格','让字身更高、靠近原来的基线'),
        ('收紧常见字串内的空隙，先看连笔和角标','放开挤成一团的短字串，复核负号和角标'),
        ('压缩同一串内部的留白，别动段间距','恢复单字间的小缝，保持整体纸格和段间距')]
    print('优先核查',pairs[priority][0 if tighten else 1])

def main():
    import sys
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper',choices=PAPERS,required=True)
    parser.add_argument('--reference',type=Path,nargs='+',required=True,help='One writer, one type of paper and text, no generated images')
    parser.add_argument('--test',type=Path,nargs='*',default=[])
    parser.add_argument('--check-references',action='store_true',
                        help='compare each original to the others (six usable pages or more)')
    parser.add_argument('--lines',type=int,help='number of writing slots, including internal blank lines')
    parser.add_argument('--start',type=float,help='first baseline as percentage of frame height')
    parser.add_argument('--end',type=float,default=95,help='bottom safe baseline in percent')
    parser.add_argument('--aspect',type=float,default=1.,help='output width divided by height')
    args=parser.parse_args()
    if (args.lines is None) != (args.start is None):
        parser.error('use --lines and --start together')
    counts={}
    seen=set()
    originals=[]
    def read(path, label, reference=False):
        try:
            with path.open('rb') as file:
                digestor=sha256()
                for chunk in iter(lambda:file.read(1024*1024), b''):
                    digestor.update(chunk)
                digest=digestor.digest()
            if digest in seen:
                print(label,'duplicate excluded')
                return
            seen.add(digest)
            guide={"want_pattern":True,"check_faint":True}
            profiles=[]
            try:
                n,v=measure(path,args.paper,profiles=profiles,guide=guide)
            finally:
                if guide.get("faint_rules"):
                    print(label,'inspect faint rules at % (no extra score)',guide["faint_rules"]["extra_y_pct"])
            if guide["pixels"] in seen:
                print(label,'duplicate pixels excluded')
                return
            seen.add(guide["pixels"])
            pattern=guide.get("pattern")
            suspect=possible_copy(pattern,profiles,originals)
            if suspect:
                print(label,'possible copy of',suspect['matches'],'excluded, check rows %',suspect['rows_pct'])
                return
            if reference:
                originals.append((label,pattern,profiles))
            counts[path]=n
            print(label,n,*['%.3f'%item for item in v])
            return v
        except (ValueError,OSError,Image.DecompressionBombError) as e:
            reason='unreadable file or unsupported image'
            if isinstance(e,ValueError) and str(e).startswith(('too few','no stable','few separated','invalid EXIF','need RGB','check contrast','dotted guide','not enough blue','need visible','insufficient written')):
                reason=str(e)
            print(label,'manual review:',reason)
    print('photo  rows  pitch/width  ink/pitch  gap/ink  gap_fraction')
    usable=[]
    refs=[]
    for idx,p in enumerate(args.reference,1):
        v=read(p,'ref-'+str(idx),True)
        if v is None: continue
        usable.append(v)
        if counts[p]>=5:
            refs.append(v)
        else:
            print('Short reference, observation only.')
    has_full_refs=bool(refs)
    can_score=len(refs)>=5
    if not refs: refs=usable
    if not refs: parser.error('no usable pages; inspect visually')
    med=np.median(refs,axis=0)
    print('reference median',len(refs),np.round(med,3))
    if not can_score: print('Exploratory only: fewer than 5 distinct valid reference pages. No score.')
    else:
        _,lo,_,hi=spacing(med,refs)
        print('trimmed reference band',np.round(lo,3),np.round(hi,3))
    if args.check_references:
        if not has_full_refs or len(refs)<6:
            print('实拍互测需要至少六张不同且每张至少五行的同类实拍，本次跳过。')
        else:
            baseline=reference_check(refs)
            print('实拍逐页留出（仅疏密，满分 25）',np.round(baseline,2))
            print('实拍互测范围 %.2f 至 %.2f，中位数 %.2f'%(baseline.min(),baseline.max(),np.median(baseline)))
            print('实拍之间也有差异，勿据此换算笔迹相似率。')
    if args.lines is not None:
        try:
            step,cap,pages,last=plan(med,args.lines,args.start,args.aspect,args.end)
        except ValueError as exc:
            parser.error(str(exc))
        print(f'书写区建议（仅同宽取景）  首行 {args.start:.1f}%  首页面末行 {last:.1f}%  行距约占画面高度 {step:.1f}%')
        print(f'每页约 {cap} 格，至少 {pages} 页。实际以目标纸线为准，位置数字不要写到纸上。')
    for idx,p in enumerate(args.test,1):
        v=read(p,'test-'+str(idx))
        if v is None: continue
        print('relative deviations %',np.round(100*(v/med-1),1))
        if not has_full_refs:
            print('Short references, observation only.')
            continue
        guidance(med,refs,v,counts[p],args.paper)
        if can_score and counts[p]>=5:
            parts=spacing(v,refs)[0]
            print('spacing only %.2f / 25'%parts.sum(),'parts',np.round(parts,2))

if __name__=='__main__':
    main()
