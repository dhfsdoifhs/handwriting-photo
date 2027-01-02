"""Small synthetic arrays and temporary files. No user's text or photos needed."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import math
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import measure_page as m
import page_checks as pc
import review
import session


class ReferenceChecks(unittest.TestCase):
    def test_equivalent_channels_do_not_create_an_independent_page(self):
        grey=np.arange(90,dtype=np.uint8).reshape(9,10)
        rgb=np.repeat(grey[:,:,None],3,axis=2)
        opaque=np.dstack([rgb,np.full_like(grey,255)])
        self.assertEqual(m.pixel_digest(grey),m.pixel_digest(rgb))
        self.assertEqual(m.pixel_digest(opaque),m.pixel_digest(rgb))
        opaque[2,2,3]=250
        self.assertNotEqual(m.pixel_digest(opaque),m.pixel_digest(rgb))
        rgb[2,2,2]+=1
        self.assertNotEqual(m.pixel_digest(grey),m.pixel_digest(rgb))

    def test_strike_preview_checks_homographs_without_disclosing_body(self):
        report = pc.strike_checks("冬天的早晨\n\na₁−b\n早晨", ["早晨", "晚", "１", "-"])
        self.assertEqual(report["checked"], 4)
        self.assertEqual([(h["item"], h["target_lines"]) for h in report["overlaps"]],
                         [(1, [1, 4]), (3, [3]), (4, [3])])
        self.assertNotIn("早晨", str(report))
        self.assertTrue(pc.transcript_errors("a₁−b", "a1-b"))

    def test_strike_preview_bounds_and_empty_items(self):
        entry = pc.strike_checks("一\n"*8, ["一"])["overlaps"][0]
        self.assertEqual(entry["total_lines"], 8)
        self.assertEqual(len(entry["target_lines"]), 6)
        for bad in [" ", "a\nb"]:
            with self.assertRaises(ValueError):
                pc.strike_checks("abc", [bad])

    def test_script_checks_point_to_positions_without_supplying_the_readback(self):
        body = "过程\n\np₁²/2+q₂³\nU⁻¹(y)\nh⁴₃"
        risks = pc.script_checks(body)
        self.assertEqual(risks["total"], 3)
        self.assertEqual([item["target_line"] for item in risks["rows"]],[3,4,5])
        self.assertEqual(risks["rows"][0]["inspect"],["上下标","分数线"])
        self.assertEqual(risks["rows"][1]["inspect"],["上标负号"])
        self.assertNotIn("p₁²", str(risks))
        self.assertIsNone(pc.script_checks("v=4m/s\nx₁=2\n说明"))
        many=pc.script_checks("x₁²\n"*8)
        self.assertEqual((len(many["rows"]),many["total"]),(6,8))

    def test_glyph_pairs_keep_line_breaks_and_source_columns_private(self):
        body="1.  Y(s)=2/s\n\n（2） Y(s)=3/(s+2)"
        result=pc.glyph_checks(body)
        self.assertEqual(set(result["pairs"]),{"digits","symbols","repeated"})
        for kind,value in [("digits","2"),("symbols","/"),("repeated","Y(s)")]:
            a,b=result["pairs"][kind]
            self.assertEqual((a["target_line"],b["target_line"]),(1,3))
            for point in (a,b):
                row=body.splitlines()[point["target_line"]-1]
                pos=point["column"]-1
                self.assertEqual(row[pos:pos+point["length"]],value)
        self.assertEqual(a["column"],5)
        self.assertNotIn("Y(s)",str(result))
        self.assertNotIn("/(s+",str(result))

    def test_glyph_pairs_work_for_words_han_and_nonoverlapping_repetitions(self):
        self.assertIsNone(pc.glyph_checks("1. 红色\n2. Blue\n①"))
        self.assertIsNone(pc.glyph_checks("1. a\n(1) A\nx²\nb2"))
        self.assertIsNone(pc.glyph_checks("Überblick üben"))
        self.assertEqual(pc.glyph_checks("Öffnung\nÖffnung")["pairs"]["repeated"][0]["length"],7)
        pair=pc.glyph_checks("分分分")["pairs"]["repeated"]
        self.assertEqual([r["length"] for r in pair],[1,1])
        self.assertLessEqual(pair[0]["column"]+pair[0]["length"],pair[1]["column"])
        pair=pc.glyph_checks("先看末行\n先看文字")["pairs"]["repeated"]
        self.assertEqual(pair[0]["length"],2)

    def test_glyph_pairs_avoid_question_numbers_and_do_not_combine_digit_levels(self):
        self.assertIsNone(pc.glyph_checks("21. 题\n2"))
        self.assertIsNone(pc.glyph_checks("2\n₂\n²"))
        self.assertEqual(set(pc.glyph_checks("²\n²")["pairs"]),{"digits"})
        self.assertEqual(pc.glyph_checks("2.7\n2.9")["pairs"]["digits"][0]["column"],1)
        pairs=pc.glyph_checks("a²+8\nb²+8")["pairs"]
        self.assertEqual(pairs["digits"][0]["column"],4)
        self.assertEqual(pairs["symbols"][0]["column"],3)
        self.assertNotIn("repeated",pairs)
        many=pc.glyph_checks("测量 7+7\n"*300)
        self.assertTrue(all(len(v)==2 for v in many["pairs"].values()))

    def test_glyph_focus_prefers_larger_observed_loss_only(self):
        self.assertIsNone(review.glyph_focus([9,9,None,6,4]))
        self.assertIsNone(review.glyph_focus([None]*5))
        for expected,values in [("同字变化",[7,9,5,6,2]),("数字轮廓",[9,9,3,5,3]),
                                ("符号与分式",[8,9,None,4,3]),("文字结构",[6,9,None,6,None]),
                                ("字母笔势",[9,7,None,None,None])]:
            before=values[:]
            self.assertEqual(review.glyph_focus(values)["part"],expected)
            self.assertEqual(before,values)

    def test_signed_stems_across_resolutions(self):
        for pitch in [32, 46, 60, 110, 180]:
            y, x = np.indices((int(pitch*.65), 7*pitch))
            for degrees in [-22, -12, 0, 8, 18, 26]:
                with self.subTest(pitch=pitch, degrees=degrees):
                    mask = (x+y*np.tan(np.deg2rad(degrees))) % (.42*pitch) < .057*pitch
                    curve = m.stem_curve(mask, pitch)
                    result = m.stem_summary({i: curve for i in range(5)})
                    self.assertEqual(result["lines"], 5)
                    self.assertAlmostEqual(result["deg"], degrees, delta=3.)

    def test_formula_cues_include_letter_subscripts_primes_and_lookalikes(self):
        body = "x_a=y_{b}\n\nh′(x)=2z\nf'(x)=5s\n1l+0O=0\nwe'll use file_name"
        report = pc.script_checks(body)
        self.assertEqual([r["target_line"] for r in report["rows"]],[1,3,4,5])
        self.assertEqual(report["rows"][0]["inspect"],["右下标"])
        self.assertEqual(set(report["rows"][1]["inspect"]),{"导数撇","易混的数字和字母"})
        self.assertEqual(report["rows"][1]["inspect"],report["rows"][2]["inspect"])
        self.assertNotIn("2z", str(report))
        self.assertIsNone(pc.script_checks("don't, we're here\nfile_name\nfoo_x"))
        self.assertTrue(pc.transcript_errors("2z","22"))
        self.assertTrue(pc.transcript_errors("f′(x)","f(x)"))

    def test_distinct_numeric_indices_keep_signs_and_values_out_of_hints(self):
        cue = "同一字母的不同数字下标"
        hints = pc.script_checks("r₁=−4，r₂=7\n\n3θ₁₀+θ_{11}/2\np_3+p₄")
        self.assertEqual(hints["total"],3)
        self.assertEqual(hints["rows"],[
            dict(target_line=1,inspect=[cue]),
            dict(target_line=3,inspect=[cue,"分数线"]),
            dict(target_line=4,inspect=[cue,"右下标"])])
        for value in ("r₁","θ","₁₀","−4","p_3"):
            self.assertNotIn(value,str(hints))
        self.assertTrue(pc.transcript_errors("r₁=−4，r₂=7","r₂=−4，r₁=7"))
        self.assertTrue(pc.transcript_errors("r₁=−4，r₂=7","r₁=4，r₂=7"))
        self.assertTrue(pc.transcript_errors("r₁","r_1"))

    def test_numeric_index_comparison_is_local_to_a_variable_and_line(self):
        for text in ("file_1+file_2","Q₁+q₂","m₁+p₂","θ₁+θ₁","x₁+x_{1}",
                     "X₁₀+X_10","x_13a+x_15b","n₁+n1","x¹+x²"):
            self.assertFalse(pc.different_indices(text),text)
        self.assertIsNone(pc.script_checks("x₁=0\nx₂=2"))
        self.assertTrue(pc.different_indices("2s_10+5s_12"))
        self.assertTrue(pc.different_indices("A₁₁=A₁+1"))
        self.assertTrue(pc.different_indices("设ξ₀=ξ₁"))

    def test_repeated_index_alerts_do_not_hide_other_dangers(self):
        report=pc.script_checks("a₁,a₂\n"*9+"F⁻¹(x)\naB(t)=3\nf′(x)=2")
        self.assertEqual((len(report["rows"]),report["total"]),(6,12))
        self.assertEqual([r["target_line"] for r in report["rows"]][-3:],[10,11,12])

    def test_many_subscripts_do_not_hide_a_late_negative_exponent(self):
        report = pc.script_checks("u_a=v_b\n"*9+"\ng(t)=e⁻²ᵗ")
        self.assertEqual(report["total"],10)
        self.assertEqual(len(report["rows"]),6)
        self.assertEqual(report["rows"][-1],dict(target_line=11,inspect=["上标负号"]))

    def test_script_checks_separate_compact_factor_from_function(self):
        hints = pc.script_checks("aF(t)=1\n\nθG（u）=4/3\n3sM(s)=0")
        self.assertEqual([row["target_line"] for row in hints["rows"]], [1,3,4])
        self.assertEqual(hints["rows"][1]["inspect"], ["紧贴函数的前置字母","分数线"])
        self.assertNotIn("aF",str(hints))
        self.assertIsNone(pc.script_checks("getX(t)\nplain_A(q)\nG(t)\nA + B(x)"))
        self.assertIn("【a】", pc.transcript_errors("aF(t)=1", "F(t)=1")[0])

    def test_new_risks_are_not_hidden_by_repeated_formula_lines(self):
        hints = pc.script_checks("2Z=0\n"*9+"v\u0304(t)=0\nsG(s)=0\nf′(x)=0")
        self.assertEqual((len(hints["rows"]),hints["total"]),(6,12))
        self.assertEqual([row["target_line"] for row in hints["rows"]][-3:],[10,11,12])
        self.assertIn("附加笔画", hints["rows"][-3]["inspect"])
        self.assertIsNone(pc.script_checks("O\u0308ffnung u\u0308ben"))
        self.assertEqual(pc.script_checks("ẋ=2")["rows"][0]["inspect"],["附加笔画"])

    def test_combining_insertions_and_omissions_are_legible(self):
        for stroke,code,label in [("\u0304","0304","上横线"),("\u0305","0305","上划线"),
                                  ("\u20d7","20D7","向右箭头"),("\u0329","0329","组合符号")]:
            plain, marked = "v+1", "v"+stroke+"+1"
            for left,right,verb in [(plain,marked,"多写"),(marked,plain,"漏写")]:
                error, = pc.transcript_errors(left,right)
                self.assertIn("◌"+stroke,error)
                self.assertIn("U+"+code+" "+label,error)
                self.assertIn(verb,error)
        self.assertIn("U+0307 上点", pc.transcript_errors("x", "ẋ")[0])
        self.assertEqual(pc.transcript_errors("ẋ", "x\u0307"), [])

    def test_combining_replacement_retains_both_marks_bounded(self):
        issue, = pc.transcript_errors("v\u0304","v\u20d7")
        for cue in ("U+0304","U+20D7","读成"):
            self.assertIn(cue,issue)
        self.assertIn("【 】", pc.transcript_errors("A B","AB")[0])
        self.assertIn("【i】", pc.transcript_errors("i+x","+x")[0])
        long = pc.difference_text("".join(map(chr, range(0x300,0x380))))
        self.assertLessEqual(long.count("U+"),3)
        self.assertIn("…",long)

    def test_unstable_or_short_stems_are_silent(self):
        self.assertIsNone(m.stem_curve(np.ones((12, 3), bool), 22))
        self.assertIsNone(m.stem_curve(np.zeros((120, 200), bool), 75))
        flat = np.ones(33)
        peak = np.exp(-((np.arange(33)-16)/3)**2)
        self.assertIsNone(m.stem_summary({i: peak for i in range(4)}))
        self.assertIsNone(m.stem_summary({i: flat for i in range(9)}))
        self.assertIsNone(m.stem_summary({i: np.roll(peak, 8 if i%2 else -8) for i in range(8)}))
        self.assertIsNone(m.stem_summary({i: peak if i<4 else flat for i in range(6)}))

    def test_direction_alert_needs_consistent_references_and_a_large_change(self):
        def page(deg, spread=1):
            return dict(deg=deg, mad=spread, lines=6)
        ref = page(5)
        self.assertIsNone(pc.stem_check([], page(20)))
        self.assertIsNone(pc.stem_check([ref, None, None], page(20)))
        self.assertIsNone(pc.stem_check([ref, page(-19)], page(20)))
        self.assertIsNone(pc.stem_check([ref], page(12)))
        self.assertIsNone(pc.stem_check([ref], page(16, 5)))
        for aim, sign in [(17, '偏右'), (-6, '偏左')]:
            alert = pc.stem_check([ref, page(4)], page(aim))
            self.assertIn(sign, alert['check'])
            self.assertEqual(alert['reference_deg'], 4.5)
            self.assertNotIn('earned', alert)
            self.assertNotIn('change', alert)

    def test_stem_check_uses_best_and_never_replaces_decision(self):
        folder = Path("private")
        def guide(deg):
            return {"stems": dict(deg=deg, mad=1, lines=9)}
        job = {"references":["ref"],"rounds":[
            dict(file=name,visual=[[0],[0],[0],[5,5]]) for name in ('best','last')]}
        guides = {folder/'best':guide(16),folder/'last':guide(-16),folder/'ref':guide(0)}
        data = SimpleNamespace(guides=guides)
        decision = dict(best=1,history=[{},{}],action="revise",category="布局",change="原建议")
        result = dict(decision)
        pc.add_diagnostics(result,job,data,folder)
        self.assertIn("偏右",result.pop("stem_check")["check"])
        self.assertEqual(decision,result)
        guides[folder/'best']['warning']="核对纸样"
        pc.add_diagnostics(result,job,data,folder)
        self.assertEqual(decision,result)

    def test_unruled_diagnostics_are_not_a_replacement_gap_score(self):
        # A synthetic line with joined words, two long pauses and no short gap.
        fragment=(40.,.47,.08,np.array([.64,.75,.64]),np.array([.55,.51]),100,223)
        rows={120+50*i:[fragment] for i in range(4)}
        self.assertIsNone(m.unruled_summary(rows,(700,800)))
        rows[320]=[fragment]
        signals=m.unruled_summary(rows,(700,800))
        self.assertEqual(signals["lines"],5)
        self.assertAlmostEqual(signals["values"]["wide_gap_pitch"],.53,places=3)
        self.assertNotIn("spacing",signals)
        self.assertFalse(pc.unruled_comparison([None,None],signals))
        first=dict(values=dict(run_pitch=.5,wide_gap_pitch=.4))
        ref=pc.unruled_comparison([first],signals)
        self.assertEqual(ref["samples"],1)
        self.assertIn("连续有墨",str(ref["hints"]))
        self.assertIn("较大空隙",str(ref["hints"]))
        self.assertNotIn("earned",ref)

    def test_unruled_reference_median_weights_whole_pages(self):
        a=dict(lines=14,values=dict(stroke_pitch=.05, run_pitch=.3,wide_gap_pitch=1.))
        b=dict(lines=5,values=dict(stroke_pitch=.07, run_pitch=.6))
        c=dict(lines=8,values=dict(stroke_pitch=.09, run_pitch=.9))
        cue=pc.unruled_comparison([a,b,c])
        self.assertEqual(cue["median"],dict(stroke_pitch=.07,run_pitch=.6))
        self.assertNotIn("observed",cue)

    def test_count_types_are_not_interchangeable(self):
        self.assertEqual(pc.mark_counts("1/2/0"), (3,[1,2,0]))
        self.assertEqual(pc.mark_counts(3), (3,None))
        for bad in ("3/2", "-1", "1/2/-3", 1.5, True, "a/b/c"):
            with self.assertRaises(ValueError):
                pc.mark_counts(bad)

    def test_mixed_gap_directions_are_local_only(self):
        r = np.array([.06,.5,.15,.25])
        draft = np.array([.06,.5,.19,.21])
        feedback = review.spacing_feedback(draft,[r]*5,"dotted")
        self.assertTrue(any("相反" in h for h in feedback["hints"]))
        self.assertNotIn("整页缩小", str(feedback))
        self.assertIn("相反",review.gap_change(draft,[r]*5,"dotted")[1]["change"])
        message = io.StringIO()
        with redirect_stdout(message):
            m.guidance(r,[r]*5,draft,8,"dotted")
        self.assertIn("相反",message.getvalue())
        self.assertNotIn("收紧",message.getvalue())

    def test_line_cue_can_shorten_or_open_without_scaling(self):
        band = [[.06,.48,.12,.23],[.07,.54,.16,.26]]
        r=dict(ink_spans=[(24,65,300,180,38,1100)])
        tip=pc.line_tip(r,band,[.065,.50,.19,.37])
        self.assertEqual(tip["shift_ink_height"],-1.)
        self.assertLess(tip["try_end_pct"],tip["end_pct"])
        r=dict(ink_spans=[(26,63,300,60,48,1000)])
        self.assertGreater(pc.line_tip(r,band,[.065,.50,.19,.17])["shift_ink_height"],0)
        self.assertIsNone(pc.line_tip(r,band,[.065,.50,.19,.24]))
        self.assertIsNone(pc.line_tip(r,None,[.065,.50,.19,.17]))
        self.assertIsNone(pc.line_tip(dict(ink_spans=[(24,88,300,60,40,1000)]),band,[.06,.5,.2,.17]))
        r["warning"]="uncertain"
        self.assertIsNone(pc.line_tip(r,band,[.065,.50,.19,.17]))

    def test_focus_needs_two_bands_and_visual_evidence(self):
        source=[.3,.32,.37]
        sharp=pc.focus_check(source,[.49,.51,None])
        self.assertIn("偏锐",pc.focus_repair(sharp,3))
        self.assertIsNone(pc.focus_repair(sharp,4))
        self.assertIsNone(pc.focus_repair(sharp,None))
        self.assertIsNone(pc.focus_repair(pc.focus_check(source,[.45,None,.35]),2))
        self.assertIsNone(pc.focus_repair(pc.focus_check(source,[.45,.19,.35]),1))
        self.assertIn("减少柔化",pc.focus_repair(pc.focus_check(source,[.12,.12,.12]),2))

    def test_focus_does_not_replace_the_main_edit(self):
        folder=Path("page")
        pages=SimpleNamespace(guides={folder/"shot":{"edge":[.5,.49,.51]}})
        draft=dict(file="shot",visual=[[],[],[],[4,3]],notes=["","","","too sharp"])
        job=dict(initial={"softness":[.3,.31,.3]},rounds=[draft])
        for kind in ("疏密","字形","布局","改笔","成像"):
            with self.subTest(kind=kind):
                info=dict(action="revise",best=1,category=kind,change="original",
                          history=[{}],evidence="primary")
                if kind=="疏密":
                    info.update(metric="gap_fraction",band=[.1,.2],observed=.37)
                original=info.copy()
                pc.add_diagnostics(info,job,pages,folder)
                if kind=="成像":
                    self.assertIn("偏锐",info["change"])
                    self.assertNotIn("deferred",info["focus"])
                    self.assertEqual(info["evidence"],"primary")
                else:
                    self.assertIn("deferred",info.pop("focus"))
                    self.assertEqual(info,original)
        for action,stale in (("revise",1),("recheck",0),("keep_best",0)):
            info=dict(action=action,best=1,stale=stale,category="疏密",history=[{}])
            pc.add_diagnostics(info,job,pages,folder)
            self.assertNotIn("deferred",info["focus"])
            self.assertNotIn("change",info)

    def test_unicode_nfc_and_visual_layout(self):
        self.assertFalse(pc.transcript_errors("记：e\u0301\nA + 2", "记：é A+2"))
        self.assertFalse(pc.transcript_errors("甲，乙 (3)f=1", "甲，\n乙(3) f = 1"))
        for want, got in [("1.2", "12"), ("a²","a2"), ("T₁","T1"), ("−5","5"),
                          ("Ø","0"), ("K","k"), ("20 km","20km"),
                          ("x×y","xxy"), ("A B","AB"), ("问(2)甲","问甲"),
                          ("A≥0","A>0"), ("a=(n+1)/5","a=n+1/5"), ("0", "O"),
                          ("甲", "甲旧题"), ("(3)前","(3)前。")]:
            with self.subTest(want=want,got=got):
                self.assertTrue(pc.transcript_errors(want,got))

    def test_mark_plan_counts_sites_not_groups(self):
        self.assertEqual(pc.mark_plan(1,[4,6],5)["suggested"],1)
        self.assertEqual(pc.mark_plan(1,[4,6],4.99)["suggested"],0)
        self.assertEqual(pc.mark_plan(0,[8,4],25)["suggested"],0)
        self.assertEqual(pc.mark_plan(3,[12],8)["suggested"],2)
        for data in [(1,[],10),(0,[None],10),(-1,[1],2),(1,[1],0),(0,[1],math.inf)]:
            with self.assertRaises(ValueError):
                pc.mark_plan(*data)

    def test_equivalent_lines_and_anchor_indices(self):
        a = [(.1*i,8,[.05,.4,.12,.16+i*.01],[.05,.12,.1,.5]) for i in range(6)]
        self.assertIsNone(pc.effective_lines(a[:4]))
        self.assertEqual(pc.effective_lines(a),3)
        ex = pc.examples([(4,a)], [.05,.4,.12,.20])
        self.assertEqual(ex["typical"]["reference"],4)
        self.assertEqual(ex["typical"]["y_pct"],40.)
        self.assertLess(ex["close"]["gap_fraction"],ex["typical"]["gap_fraction"])
        self.assertIsNone(pc.examples([(4,[])],[.05,.4,.12,.2]))

    def test_spacing_alerts_do_not_override_an_unreliable_grid(self):
        layout = dict(first_pct=19,last_written_pct=70,pitch_pct=6)
        guide = dict(written_pct=[20,33,43,71])
        self.assertNotIn("check",pc.layout_check(layout,guide))
        guide["written_pct"].append(80)
        self.assertIn("check",pc.layout_check(layout,guide))
        guide["warning"] = "wrong grid"
        self.assertIsNone(pc.layout_check(layout,guide))

    def test_exif_display_order_all_eight_including_mirrors(self):
        data = np.zeros((407,413),dtype=np.uint8)
        data[0,0],data[0,-1],data[-1,0],data[-1,-1] = 1,2,3,4
        im=Image.fromarray(data)
        orders=["1234","2143","4321","3412","1324","3142","4231","2413"]
        for code,expected in enumerate(orders,1):
            im.getexif()[274] = code
            a=m.displayed_pixels(im)
            self.assertEqual(a.shape,(407,413) if code<=4 else (413,407))
            self.assertEqual("".join(map(str,[a[0,0],a[0,-1],a[-1,0],a[-1,-1]])),expected)
        self.assertEqual(im.getpixel((0,0)),1)

    def test_softness_reads_edges_only_where_supported(self):
        bands = np.full((900,900),230,dtype=np.uint8)
        x = np.arange(900)
        sharp = np.where((x%25)<5,40,230)
        ramp = np.array([226,189,124,70,57,70,124,189,226]+[230]*16)
        bands[140:355,:]=sharp
        bands[400:580,:]=ramp[x%25]
        copy = bands.copy()
        top,middle,bottom=m.edge_readings(bands)
        self.assertGreater(top,middle)
        self.assertIsNone(bottom)
        np.testing.assert_array_equal(copy,bands)
        self.assertEqual(m.edge_readings(bands[:,:600]),[None]*3)
        self.assertNotIn("check",pc.focus_check([top,None,None],[top,middle,None]))
        self.assertIn("上",pc.focus_check([middle,None,None],[top,middle,None])["check"])
        self.assertIn("check",pc.focus_check([None]*3,[top,middle,None]))


class DiskFlow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.page = self.base/"本地 page"
        self.target = self.base/"target.txt"
        self.target.write_text("3. 解 x₁=−2.5 m",encoding="utf-8-sig")
        self.readback = self.base/"read.txt"
        self.readback.write_text("3.解 x₁ = −2.5 m",encoding="utf8")
        self.ref = self.pic("ref",1)
        self.candidate = self.pic("candidate",2)

    def pic(self,name,value):
        path = self.base/(name+".png")
        pixels = np.full((450,450),230,dtype=np.uint8)
        pixels[22:80, :11] = value
        info=PngImagePlugin.PngInfo()
        info.add_text("caption",name)
        Image.fromarray(pixels).save(path,pnginfo=info)
        return path

    def ruled(self, seed, scale=1, *, faint=0):
        # Independent block patterns over the same printed form.
        rng = np.random.default_rng(seed)
        a = np.full((900,900),240,dtype=np.uint8)
        a[:,65:67] = 110
        for row,y in enumerate(range(75,856,60)):
            a[y:y+2,35:-35] = 205 if row<faint else 100
            if row==0:
                continue
            x = rng.integers(110,182)
            while x < 760:
                width = rng.integers(4,21)
                a[y-rng.integers(21,38):y-5,x:x+width] = 19
                x += width + rng.integers(4,23)
        path = self.base/f"sample-{seed}-{scale}-{faint}.png"
        Image.fromarray(np.repeat(np.repeat(a,scale,0),scale,1)).save(path)
        return path

    def command(self, op, **options):
        kw=dict(command=op, folder=self.page, paper="ruled", reference=[self.ref],
                limit=1, image=self.candidate, checked=True, error=None,
                notes=["top","line 2","none","lower"],scores=["78654","444","xxx","54"],
                output=self.base/"out.png")
        kw.update(options)
        return session.process(SimpleNamespace(**kw))

    def test_strike_preview_does_not_change_or_reveal_the_target(self):
        info=self.command("start",target=self.target,marks="1/1/1",strike=["8","解","-"])
        self.assertEqual(info["action"],"generate")
        self.assertEqual([item["item"] for item in info["strike_checks"]["overlaps"]],[2,3])
        log=self.page/"review.json"
        snapshot=log.read_bytes()
        self.assertNotIn(b"strike_checks",snapshot)
        self.target.write_text("unrelated text",encoding="utf8")
        fresh=self.command("status",strike=["8","注","+"],limit=3)
        self.assertEqual(fresh["strike_checks"]["overlaps"],[])
        self.assertEqual(fresh["mark_mix"],[1,1,1])
        self.assertNotIn("strike_checks",self.command("status"))
        self.assertEqual(self.command("status",strike=["解"])["strike_checks"]["overlaps"][0]["target_lines"],[1])
        self.assertEqual(log.read_bytes(),snapshot)
        # A successful preview never substitutes for the independent reading.
        self.readback.write_text("3. x₁=−2.5 m",encoding="utf8")
        result=self.command("rate",readback=self.readback,seen_marks="1/1/1")
        self.assertFalse(result["history"][0]["transcript_match"])
        self.assertEqual(result["action"],"no_valid_draft")

    def test_paired_glyph_hints_follow_locked_text_and_keep_the_best_valid_evidence(self):
        body="2. 解 Y(s)=2/s\n再看 Y(s)=2/s"
        self.target.write_text(body,encoding="utf8")
        self.readback.write_text(body,encoding="utf8")
        info=self.command("start",target=self.target,limit=3)
        self.target.write_text("另文",encoding="utf8")
        self.assertEqual(self.command("status")["glyph_checks"],info["glyph_checks"])
        opts=dict(readback=self.readback,scores=["79562","555","xxx","55"])
        seen=self.command("rate",**opts)
        self.assertEqual(seen["glyph_focus"]["part"],"同字变化")
        self.assertEqual(seen["best"],1)
        self.assertEqual(seen["history"][0]["parts"]["字形"],29)
        self.readback.write_text("2. 解 Y(s)=2/s\n再看 Y(s)=2/5",encoding="utf8")
        failed=self.command("rate",image=self.pic("wrong",3),readback=self.readback)
        self.assertFalse(failed["history"][1]["transcript_match"])
        self.assertEqual(failed["glyph_focus"],seen["glyph_focus"])
        self.assertEqual(failed["best"],seen["best"])
        self.assertEqual(failed["glyph_checks"],info["glyph_checks"])
        self.assertNotIn("glyph_focus",failed["history"][1])

    def test_invalid_preview_does_not_create_or_mutate_session(self):
        for options in [dict(marks="1"),dict(target=self.target,marks="0"),
                        dict(target=self.target,marks="0/0/0")]:
            with self.assertRaises(ValueError):
                self.command("start",strike=["旧"],**options)
            self.assertFalse(self.page.exists())
        self.command("start",target=self.target,marks=0)
        log=self.page/"review.json"
        before=log.read_bytes()
        with self.assertRaises(ValueError):
            self.command("status",strike=["旧"])
        self.assertEqual(before,log.read_bytes())

    def test_holdout_requires_a_final_choice_and_independent_pages(self):
        self.command("start",limit=1)
        with self.assertRaisesRegex(ValueError,"定稿"):
            self.command("status",holdout=[self.base/"not opened.png"])
        self.command("rate")
        log=self.page/"review.json"
        snapshot=log.read_bytes()
        other=self.pic("extra",3)
        for invalid in ([self.ref],[self.candidate],[other,other],
                        [self.pic("same as ref",1)],[self.pic("same as draft",2)],
                        [other,self.pic("new file same pixels",3)]):
            with self.assertRaisesRegex(ValueError,"重复"):
                self.command("status",holdout=invalid)
        info=self.command("status",holdout=[other])["holdout"]
        self.assertIn("missing",info)
        self.assertEqual(info["unmeasured"],[1])
        self.assertEqual(info["drafts"],[])
        self.assertEqual(log.read_bytes(),snapshot)

    def test_reserved_preflight_shows_counts_only_and_never_changes_the_primary_plan(self):
        refs=[self.ruled(i) for i in range(6)]
        extra=[self.ruled(i) for i in range(6,11)]+[self.pic("short",30),self.ruled(7,2)]
        control=self.command("start",folder=self.base/"plain",reference=refs)
        info=self.command("start",reference=refs,reserve=extra)
        preview=info.pop("reserve")
        self.assertEqual(info,control)
        self.assertEqual(set(preview),{"supplied","usable","unmeasured","possible_copies","ready","note"})
        self.assertEqual([preview[k] for k in ("supplied","usable","unmeasured","possible_copies","ready")],
                         [7,5,1,1,True])
        with self.assertRaisesRegex(ValueError,"定稿"):
            self.command("status",reserved=True)
        locked=session.load(self.page)
        self.assertEqual(locked["references"],list(map(str,refs)))
        for record,path in zip(locked["reserved"],extra):
            self.assertEqual(set(record),{"file","sha256","pixels"})
            self.assertEqual(record["sha256"],session.digest(path))
        result=self.command("rate",image=self.ruled(20))
        self.assertEqual(result,self.command("status"))
        log=self.page/"review.json"
        snapshot=log.read_bytes()
        checked=self.command("status",reserved=True)
        held=checked.pop("holdout")
        self.assertEqual(result,checked)
        self.assertEqual((held["usable"],held["unmeasured"]),(5,[6]))
        self.assertEqual(held["possible_copies"]["excluded"][0]["matches"],{"holdout":2})
        self.assertEqual(log.read_bytes(),snapshot)

    def test_reservations_block_mixed_sets_and_reused_pages(self):
        p=self.pic("extra",5)
        with self.assertRaisesRegex(ValueError,"目视"):
            self.command("start",paper="manual",reserve=[p])
        for files in ([p,p],[self.ref],[p,self.pic("same",5)],[self.pic("also used",1)]):
            with self.assertRaisesRegex(ValueError,"重复"):
                self.command("start",reserve=files)
        self.assertFalse(self.page.exists())
        info=self.command("start",reserve=[p])
        self.assertFalse(info["reserve"]["ready"])
        before=(self.page/"review.json").read_bytes()
        for reused in (p,self.pic("renamed",5)):
            with self.assertRaisesRegex(ValueError,"留出"):
                self.command("rate",image=reused)
        self.assertEqual(before,(self.page/"review.json").read_bytes())
        self.command("rate")
        with self.assertRaisesRegex(ValueError,"锁定"):
            self.command("status",holdout=[self.pic("switch",6)])
        with self.assertRaisesRegex(ValueError,"一个留出组"):
            self.command("status",holdout=[p],reserved=True)
        held=self.command("status",reserved=True)["holdout"]
        self.assertEqual(held["unmeasured_details"],[dict(input_index=1,measured_rows=0)])
        self.assertIn("missing",held)
        self.assertEqual(held["drafts"],[])

    def test_changed_or_missing_control_does_not_block_ranking_or_export(self):
        p=self.pic("extra",3)
        self.command("start",reserve=[p])
        self.pic("extra",7)
        original=self.command("rate")
        with self.assertRaisesRegex(ValueError,"留出的原样已变化"):
            self.command("status",reserved=True)
        p.unlink()
        with self.assertRaises(OSError):
            self.command("status",reserved=True)
        self.assertEqual(self.command("status"),original)
        self.assertEqual(self.command("finish")["selected"],1)

    def test_unreserved_status_requires_explicit_pages(self):
        self.command("start")
        self.command("rate")
        with self.assertRaisesRegex(ValueError,"未预留"):
            self.command("status",reserved=True)
        self.assertNotIn("holdout",self.command("status"))

    def test_close_pair_checks_omissions_without_seeing_controls_or_counting_errors(self):
        refs=[self.pic("ref"+str(i),i) for i in range(3,9)]
        original=session.inspect_file
        def inspect(path,paper,**kwargs):
            digest,_=original(path,paper,**kwargs)
            with Image.open(path) as im:
                value=im.getpixel((1,40))
            if value==40:
                return digest,None
            fraction={3:.2,4:.2,5:.25,6:.25,7:.3,8:.3,14:.21,15:.29}.get(value,.25)
            return digest,np.array([.06,.45,.15,fraction])
        with patch.object(session,"inspect_file",side_effect=inspect):
            self.command("start",reference=[self.pic("short",40),*refs],limit=3)
            self.command("rate",error="漏字",checked=False,scores=None,notes=None)
            first=self.command("rate",image=self.pic("first",14))
            self.assertNotIn("near_tie",first)
            done=self.command("rate",image=self.pic("second",15))
            pair=done["near_tie"]
            self.assertEqual((pair["selected"],pair["alternate"],pair["margin"]),(2,3,0))
            test=pair["leave_one_out"]
            self.assertEqual((test["usable"],test["selected_ahead"],test["alternate_ahead"],test["tied"]),
                             (6,2,2,2))
            self.assertEqual((test["minimum"],test["maximum"]),(-2.88,2.88))
            held=self.command("status",holdout=[self.pic("extra"+str(i),i) for i in range(16,22)])
            self.assertEqual(held["near_tie"],pair)
            self.assertEqual(self.command("finish")["near_tie"],pair)

    def test_resized_copy_cannot_supply_a_fifth_reference(self):
        refs=[self.ruled(i) for i in range(4)]
        extra=self.ruled(2,2)
        plan=self.command("start",reference=refs+[extra])
        self.assertEqual((plan["references"],plan["usable_references"]),(4,4))
        suspect,=plan["possible_copies"]["excluded"]
        self.assertEqual((suspect["input_index"],suspect["matches"]),(5,3))
        self.assertGreaterEqual(len(suspect["rows_pct"]),2)
        self.assertEqual(session.load(self.page)["references"],[str(p.resolve()) for p in refs])
        self.assertNotIn("pattern", (self.page/"review.json").read_text(encoding="utf8"))
        result=self.command("rate",image=self.ruled(5))
        self.assertNotIn("spacing",result["history"][0])
        with patch.object(sys,"argv",["measure_page.py","--paper","ruled","--reference",
                                      *map(str,refs),str(extra)]), redirect_stdout(io.StringIO()) as logs:
            m.main()
        self.assertIn("possible copy of ref-3",logs.getvalue())
        self.assertIn("No score",logs.getvalue())

    def test_deduplication_requires_recounting_before_estimation(self):
        with self.assertRaisesRegex(ValueError,"第 2 页.*第 1 页.*重数划改"):
            self.command("start",reference=[self.ruled(4),self.ruled(4,2)],
                         sample_marks=3,written_lines=5)
        self.assertFalse(self.page.exists())

    def test_resized_copies_are_excluded_only_from_independent_evidence(self):
        self.command("start",reference=[self.ruled(1)])
        self.command("rate",image=self.ruled(2))
        saved=(self.page/"review.json").read_bytes()
        reserved=[self.ruled(3),self.ruled(2,2),self.ruled(3,2),self.ruled(1,2),
                  self.ruled(4),self.ruled(5),self.ruled(6)]
        short=self.command("status",holdout=reserved)["holdout"]
        self.assertEqual(short["usable"],4)
        self.assertEqual(short["unmeasured"],[])
        self.assertIn("missing",short)
        hints=short["possible_copies"]["excluded"]
        self.assertEqual([(v["input_index"],v["matches"]) for v in hints],
                         [(2,{"round":1}),(3,{"holdout":1}),(4,{"reference":1})])
        full=self.command("status",holdout=reserved+[self.ruled(7)])["holdout"]
        self.assertEqual(full["usable"],5)
        self.assertIsNotNone(full["drafts"][0]["holdout"])
        self.assertIsNone(full["drafts"][0]["primary"])
        self.assertEqual((self.page/"review.json").read_bytes(),saved)

    def test_faint_rule_locations_do_not_credit_unmeasured_lines(self):
        page=self.ruled(20,faint=9)
        n,base=m.measure(page,"ruled")
        before=page.read_bytes()
        guide={"check_faint":True}
        details=[]
        count,values=m.measure(page,"ruled",details,guide=guide)
        self.assertEqual((n,count,len(details)),(4,4,4))
        np.testing.assert_array_equal(values,base)
        more=guide["faint_rules"]
        self.assertEqual((more["standard_rows"],more["candidate_rows"]),(4,13))
        self.assertEqual(len(more["extra_y_pct"]),9)
        self.assertLess(max(more["extra_y_pct"]),68)
        refs=[self.ruled(i) for i in range(5)]
        self.assertNotIn("faint_rules",self.command("start",reference=refs))
        result=self.command("rate",image=page)
        first=result["history"][0]
        self.assertEqual(first["faint_rules"]["extra_y_pct"],more["extra_y_pct"])
        self.assertNotIn("spacing",first)
        self.assertEqual(page.read_bytes(),before)

    def test_supplemental_rows_reject_thin_edges_but_keep_surrounding_text(self):
        page=self.ruled(23,faint=14)
        with Image.open(page) as im:
            a=np.array(im)
        # Several slanted pieces form a wide, shallow trace, with three
        # apparent gaps and enough vertical extent to resemble handwriting.
        a[320:373,90:805]=240
        for i in range(5):
            x=128+94*i
            y=337+i*5
            a[y:y+3,x:x+82]=28
        a[419:422,135:450]=22  # an edge inside a band with actual writing
        mask=m.ink_mask(a,"ruled")
        dark=m.locate(a<215)
        raw=[]
        m._measure_ink(mask,"ruled",raw,None,None,dark)
        self.assertEqual(len(raw),13)
        cue=m.faint_locations(a,mask,None,[])
        self.assertEqual(cue["candidate_rows"],12)
        self.assertFalse(any(36<y<41 for y in cue["extra_y_pct"]))
        self.assertTrue(any(44<y<48 for y in cue["extra_y_pct"]))

    def test_thin_edge_requires_a_long_run_and_few_deep_columns(self):
        a=np.zeros((45,240),bool)
        def edge():
            return m.thin_rule_fragment(a,60,*m.runs(a.sum(0)>=2))
        self.assertFalse(edge())
        a[5:8,4:49]=True
        self.assertFalse(edge())
        a[5:8,45:150]=True
        self.assertTrue(edge())
        a[8:32,15:150:4]=True
        self.assertFalse(edge())

    def shaded_sample(self, seed, scale=1, faint=14, *, dots=False, sparse=False):
        path=self.ruled(seed,scale=scale,faint=faint)
        with Image.open(path) as im:
            g=np.array(im)
        if sparse:
            g[316*scale:,80*scale:]=240
            for y in range(375,856,60):
                g[y*scale:(y+2)*scale,80*scale:-35*scale]=205
        if dots:
            for y in range(135,856,60):
                g[(y-40)*scale:(y-38)*scale,35*scale:-35*scale:2]=154
        y,x=np.indices(g.shape,dtype=np.float32)/len(g)
        paper=1-.34*y-.16*x
        data=np.rint(g*paper).astype(np.uint8)
        Image.fromarray(data).save(path)
        return path

    def test_shade_changes_only_analysis_and_agrees_on_flat_paper(self):
        for count in (0,8,14):
            path=self.ruled(9,faint=count)
            with Image.open(path) as im:
                data=np.array(im)
            original=data.copy()
            ink,printing=m.shade_masks(data)
            np.testing.assert_array_equal(ink,m.ink_mask(data,"ruled"))
            np.testing.assert_array_equal(ink,m.ink_mask(data,"ruled-shade"))
            np.testing.assert_array_equal(printing,m.light_mask(data))
            np.testing.assert_array_equal(data,original)
            n,base=m.measure(path,"ruled-light")
            n2,metrics=m.measure(path,"ruled-shade")
            self.assertEqual(n,n2)
            np.testing.assert_array_equal(metrics,base)

    def test_shade_restores_bands_under_light_gradient(self):
        for scale in (1,2):
            n,expected=m.measure(self.ruled(7,scale),"ruled")
            page=self.shaded_sample(7,scale)
            previous=page.read_bytes()
            details,guide=[],{}
            count,row=m.measure(page,"ruled-shade",details,guide=guide)
            self.assertEqual(count,n)
            np.testing.assert_array_equal(row,expected)
            grid=guide["light_grid"]
            lo,hi=grid["paper_levels"]
            self.assertGreater(hi-lo,50)
            self.assertEqual(len(grid["ink_y_pct"]),n)
            self.assertEqual(grid["measured_y_pct"],[round(x[0]*100,2) for x in details])
            np.testing.assert_array_equal(m.measure(page,"ruled-shade")[1],expected)
            self.assertEqual(page.read_bytes(),previous)

    def test_shade_rejects_dots_even_on_a_dark_gradient(self):
        for scale in (1,2):
            page=self.shaded_sample(15,scale,dots=True)
            with self.assertRaisesRegex(ValueError,"internal guides"):
                m.measure(page,"ruled-shade")

    def test_shade_does_not_measure_a_dark_empty_footer(self):
        page=self.shaded_sample(12,sparse=True)
        info={}
        _,row=review.inspect_file(page,"ruled-shade",guide=info)
        self.assertIsNone(row)
        self.assertIn("missing",info["light_grid"])
        self.assertTrue(all(y<36 for y in info["light_grid"].get("ink_y_pct",[])))

    def test_shade_uses_displayed_green_channel(self):
        path=self.shaded_sample(4)
        with Image.open(path) as im:
            green=np.asarray(im)
        rgb=np.stack((green//2,green,np.full_like(green,255)),axis=-1)
        for base,color in zip(m.shade_masks(green),m.shade_masks(rgb)):
            np.testing.assert_array_equal(base,color)

    def test_shade_flags_a_high_fragment_only_after_a_low_row(self):
        page=self.ruled(34)
        with Image.open(page) as im:
            data=np.array(im)
        data[259:313,90:820]=240
        for x in range(210,500,19):
            data[262:279,x:x+6]=19
        Image.fromarray(data).save(page)
        info={}
        n,vals=m.measure(page,"ruled-shade",guide=info)
        self.assertEqual(n,12)
        self.assertEqual(info["light_grid"]["high_y_pct"],[30.0])
        np.testing.assert_array_equal(vals,m.measure(page,"ruled-shade")[1])
        # A high line after a blank band is independent of the previous text.
        data[200:253,90:820]=240
        Image.fromarray(data).save(page)
        info={}
        n,_=m.measure(page,"ruled-shade",guide=info)
        self.assertEqual(n,12)
        self.assertNotIn("high_y_pct",info["light_grid"])
        self.assertIn(30.0,info["light_grid"]["ink_y_pct"])

    def test_shade_job_keeps_method_for_trials_and_holdout(self):
        refs=[self.shaded_sample(i) for i in range(5)]
        start=self.command("start",paper="ruled-shade",reference=refs)
        self.assertEqual(start["usable_references"],5)
        self.assertIn("局部纸面",start["light_grid"]["note"])
        self.assertEqual(self.command("status")["light_grid"],start["light_grid"])
        out=self.command("rate",image=self.shaded_sample(8))
        trial,=out["history"]
        self.assertIn("spacing",trial)
        self.assertIn("paper_levels",trial["light_grid"])
        self.assertNotIn("faint_rules",trial)
        saved=(self.page/"review.json").read_bytes()
        new=self.command("status",holdout=[self.shaded_sample(i) for i in range(10,15)])
        self.assertEqual(new["holdout"]["usable"],5)
        self.assertEqual(new["history"],out["history"])
        self.assertEqual((self.page/"review.json").read_bytes(),saved)

    def test_light_paper_uses_the_same_body_mask_for_all_print_strengths(self):
        control=self.ruled(8)
        n,base=m.measure(control,"ruled")
        for count in (0,9,14):
            light=self.ruled(8,faint=count)
            info={"check_faint":True}
            rows=[]
            before=light.read_bytes()
            with Image.open(light) as im:
                data=np.asarray(im)
                np.testing.assert_array_equal(m.ink_mask(data,"ruled"),m.ink_mask(data,"ruled-light"))
            got,metrics=m.measure(light,"ruled-light",rows,guide=info)
            self.assertEqual((got,len(rows)),(n,n))
            np.testing.assert_array_equal(metrics,base)
            self.assertEqual(info["light_grid"]["steady"],13)
            self.assertEqual(info["light_grid"]["measured_y_pct"],[round(r[0]*100,2) for r in rows])
            self.assertNotIn("faint_rules",info)
            self.assertEqual(before,light.read_bytes())

    def test_light_grid_marks_the_actual_ink_on_a_bent_page(self):
        # The first quarter of the sheet is twelve pixels higher at the fold.
        points=np.linspace(100,800,33).astype(int)
        lines=np.tile(np.arange(75,856,60)[:,None],(1,32))
        lines[:,:8]-=12
        levels=points,lines,60
        sample=np.full((900,900),240,dtype=np.uint8)
        for y in range(75,856,60):
            sample[y:y+2,280:810]=205
            sample[y-12:y-10,90:280]=205
            if y>75:
                for x in range(120,240,14):
                    sample[y-42:y-18,x:x+8]=45
        file=self.base/"bent.png"
        Image.fromarray(sample).save(file)
        with patch.object(m,"locate",return_value=levels):
            guide={}
            n,metrics=m.measure(file,"ruled-light",guide=guide)
            np.testing.assert_array_equal(m.measure(file,"ruled-light")[1],metrics)
        grid=guide["light_grid"]
        self.assertEqual(n,13)
        self.assertEqual(grid["ink_y_pct"],[round((y-30.5)/9,2) for y in range(135,856,60)])
        self.assertEqual(grid["measured_y_pct"],[round((y-18.5)/9,2) for y in range(135,856,60)])

    def test_light_set_stays_locked_for_reference_draft_and_holdout(self):
        refs=[self.ruled(i,faint=14) for i in range(5)]
        clone=self.ruled(2,scale=2,faint=14)
        initial=self.command("start",paper="ruled-light",reference=refs+[clone])
        self.assertEqual(initial["usable_references"],5)
        self.assertEqual(len(initial["light_grid"]["references"]),5)
        self.assertTrue(all(v["used"] for v in initial["light_grid"]["references"]))
        self.assertEqual(initial["possible_copies"]["excluded"][0]["matches"],3)
        self.assertEqual(session.load(self.page)["paper"],"ruled-light")
        before=(self.page/"review.json").read_bytes()
        self.assertEqual(self.command("status")["light_grid"],initial["light_grid"])
        self.assertEqual((self.page/"review.json").read_bytes(),before)
        result=self.command("rate",image=self.ruled(9,faint=14))
        row,=result["history"]
        self.assertIn("spacing",row)
        self.assertEqual(len(row["light_grid"]["measured_y_pct"]),13)
        self.assertNotIn("faint_rules",row)
        seen=(self.page/"review.json").read_bytes()
        status=self.command("status",holdout=[self.ruled(i,faint=14) for i in range(10,15)])
        self.assertEqual(status["holdout"]["usable"],5)
        self.assertEqual(status["history"],result["history"])
        self.assertEqual((self.page/"review.json").read_bytes(),seen)

    def test_light_grid_locks_out_short_or_disagreeing_series(self):
        sample=np.zeros((1000,200),bool)
        sample[::5,:]=True
        def levels(coords,step=45):
            return (None,np.repeat(np.asarray(coords)[:,None],32,1),step)
        y=np.arange(100,900,45)
        good=levels(y)
        for paper,body in [(levels(y[:11]),None),(levels(y[:13]),None),
                           (good,levels(y[3:]+16)),(good,levels(y,34)),
                           (levels(y+np.tile([9,-9],9)),None)]:
            with self.subTest(n=len(paper[1])):
                with patch.object(m,"locate",side_effect=[paper,body]):
                    with self.assertRaises(ValueError):
                        m.light_levels(sample,sample,{})
        with patch.object(m,"locate",side_effect=[good,levels(y[5:])]):
            info={}
            self.assertIs(m.light_levels(sample,sample,info),good)
            self.assertEqual(info["anchors"],info["aligned"])
        with self.assertRaisesRegex(ValueError,"contrast"):
            m.light_levels(~sample,sample,{})

    def test_light_grid_is_not_a_fallback_for_text_or_secondary_guides(self):
        path=self.ruled(14,faint=14)
        with Image.open(path) as im:
            a=np.array(im)
        for y in range(135,856,60):
            a[y-40:y-38,35:-35:3]=200
        Image.fromarray(a).save(path)
        info={}
        with self.assertRaisesRegex(ValueError,"internal guides"):
            m.measure(path,"ruled-light",guide=info)
        self.assertIn("missing",info["light_grid"])
        invalid=self.command("start",paper="ruled-light",reference=[path,self.ref])
        self.assertEqual(invalid["usable_references"],0)
        self.assertNotIn("median",invalid)
        self.assertTrue(all(not ref["used"] for ref in invalid["light_grid"]["references"]))
        self.assertNotIn("spacing",self.command("rate")["history"][0])

    def test_a_broad_dark_fill_can_split_a_rule_without_becoming_a_text_row(self):
        path=self.ruled(16,faint=14)
        with Image.open(path) as im:
            a=np.array(im)
        a[260:312,100:810]=240
        for x in (128,289,450,611):
            a[284:304,x:x+148]=34
        Image.fromarray(a).save(path)
        info={}
        n,_=m.measure(path,"ruled-light",guide=info)
        self.assertEqual(n,12)
        grid=info["light_grid"]
        self.assertTrue(any(start<=32.6<=end for start,end in grid["irregular_pct"]))
        self.assertFalse(any(30<y<35 for y in grid["measured_y_pct"]))

    def test_light_grid_excludes_the_full_cell_below_an_offset_header(self):
        path=self.ruled(16,faint=14)
        base=[]
        m.measure(path,"ruled-light",base)
        with Image.open(path) as im:
            a=np.array(im)
        a[75:77,35:-35]=240
        a[65:67,35:-35]=205
        Image.fromarray(a).save(path)
        rows=[]
        info={}
        n,values=m.measure(path,"ruled-light",rows,guide=info)
        grid=info["light_grid"]
        self.assertEqual((n,grid["intervals"],grid["steady"]),(12,13,12))
        self.assertEqual(len(grid["ink_y_pct"]),n)
        start,end=grid["irregular_pct"][0]
        self.assertTrue(start<100*base[0][0]<end)
        self.assertEqual([r[0] for r in rows],[r[0] for r in base[1:]])
        np.testing.assert_array_equal(values,m.measure(path,"ruled-light")[1])

    def test_light_grid_checks_local_distance_even_when_medians_look_regular(self):
        lines=np.array([[50,70,80,80,90],[120,137,140,150,165]])
        self.assertEqual(np.diff(np.median(lines,axis=1)).item(),60)
        self.assertFalse(m.light_regular(lines,60).item())
        for step in [54,66]:
            self.assertFalse(m.light_regular(np.array([[30]*5,[30+step]*5]),60).item())

    def test_light_grid_skips_overwide_rows_without_counting_their_ink(self):
        path=self.ruled(16,faint=14)
        with Image.open(path) as im:
            a=np.array(im)
        # A broad shape followed by narrow strokes in the same band.
        a[260:312,100:810]=240
        a[284:304,128:276]=34
        for x in (289,321,353):
            a[284:304,x:x+18]=34
        Image.fromarray(a).save(path)
        info={}
        n,values=m.measure(path,"ruled-light",guide=info)
        self.assertEqual(n,12)
        y,=info["light_grid"]["skipped_y_pct"]
        self.assertAlmostEqual(y,32.6,delta=.2)
        self.assertNotIn(y,info["light_grid"]["measured_y_pct"])
        self.assertTrue(np.isfinite(values).all())

    def test_light_mode_cli_accepts_a_predeclared_page_and_never_awards_four_references(self):
        refs=[self.ruled(i,faint=14) for i in range(4)]
        draft=self.ruled(9,faint=14)
        argv=["measure_page.py","--paper","ruled-light","--reference",*map(str,refs),"--test",str(draft)]
        with patch.object(sys,"argv",argv), redirect_stdout(io.StringIO()) as logs:
            m.main()
        self.assertIn("No score",logs.getvalue())
        self.assertIn("13",logs.getvalue())
        self.assertNotIn("inspect faint rules",logs.getvalue())

    def test_segmented_frame_needs_both_concentration_and_thin_strokes(self):
        mask=np.zeros((48,640),bool)
        for i in range(10):
            mask[15:18,40*i:40*i+25]=True
        mask[5:40,396:398]=True
        starts,ends=m.runs(mask.sum(0)>=2)
        self.assertFalse(m.thin_rule_fragment(mask,60,starts,ends))
        row=np.nonzero(mask)[0]/60
        self.assertTrue(m.thin_rule_fragment(mask,60,starts,ends,row))
        mask[4:30,0:390:6]=True
        self.assertFalse(m.thin_rule_fragment(mask,60,starts,ends,np.nonzero(mask)[0]/60))

    def test_faint_reference_is_reported_but_not_a_full_sample(self):
        plan=self.command("start",reference=[self.ruled(0,faint=9),self.ruled(1)])
        self.assertEqual(plan["usable_references"],1)
        r,=plan["faint_rules"]["references"]
        self.assertEqual((r["reference"],r["standard_rows"],r["candidate_rows"]),(1,4,13))
        self.assertEqual(self.command("status")["faint_rules"],plan["faint_rules"])

    def test_wholly_pale_paper_is_visual_only(self):
        page=self.ruled(4,faint=14)
        with self.assertRaises(ValueError):
            m.measure(page,"ruled")
        plan=self.command("start",reference=[page])
        self.assertEqual(plan["usable_references"],0)
        self.assertIn("missing",plan)
        r,=plan["faint_rules"]["references"]
        self.assertIsNone(r["standard_rows"])
        self.assertEqual(r["candidate_rows"],13)
        self.assertNotIn("median",plan)
        self.assertNotIn("pattern",json.dumps(plan))

    def test_weak_evidence_does_not_omit_pages(self):
        field=np.full((10,10),.1,dtype=np.float32)
        a=(1.,field)
        lines=[(.2,np.ones((4,96))),(.5,np.ones((4,96)))]
        known=[(1,a,lines)]
        # Two local matches and a near-coincident whole form are both needed.
        displaced=[dict(draft_y_pct=y,source_y_pct=y+3) for y in (20,50)]
        with patch.object(m,"overlap_lines",return_value=displaced):
            self.assertIsNone(m.possible_copy(a,lines,known))
        with patch.object(m,"overlap_lines",side_effect=AssertionError("screen failed")):
            self.assertIsNone(m.possible_copy(a,lines[:1],known))
            self.assertIsNone(m.possible_copy((1.1,field),lines,known))
            self.assertIsNone(m.possible_copy((1.,-field),lines,known))

    def test_older_page_does_not_accept_an_opaque_copy_of_an_original(self):
        saved=self.base/"copy.png"
        with Image.open(self.ref) as im:
            im.convert("RGBA").save(saved)
        self.assertEqual(self.command("start",reference=[self.ref,saved])["references"],1)
        job=session.load(self.page)
        job.pop("reference_pixels")
        session.save(self.page,job)
        with self.assertRaisesRegex(ValueError,"原样的像素相同"):
            self.command("rate",image=saved)
        self.assertEqual(session.load(self.page)["rounds"],[])
        self.command("rate")
        with self.assertRaisesRegex(ValueError,"重复"):
            self.command("status",holdout=[saved])

    def test_holdout_exposes_opposite_direction_without_changing_rank(self):
        # Use the real byte and pixel duplicate checks. Supply known spacing
        # vectors so the synthetic review has a predictable reversed result.
        refs=[self.pic("ref"+str(i),i) for i in range(3,8)]
        extra=[self.pic("other"+str(i),i) for i in range(8,13)]
        fixed=self.pic("fixed",14)
        better=self.pic("better",15)
        original=session.inspect_file
        def inspect(path,paper,**kwargs):
            digest,_=original(path,paper,**kwargs)
            with Image.open(path) as im:
                value=im.getpixel((1,40))
            fraction=.3 if 8<=value<=12 or value==14 else .2
            return digest,np.array([.06,.45,.15,fraction])
        with patch.object(session,"inspect_file",side_effect=inspect):
            self.command("start",reference=refs,limit=3)
            self.command("rate",error="漏一字",checked=False,scores=None,notes=None)
            self.command("rate",image=fixed)
            self.command("rate",image=better)
            log=self.page/"review.json"
            snapshot=log.read_bytes()
            before=self.command("status")
            info=self.command("status",holdout=extra)
            check=info.pop("holdout")
            self.assertEqual(before,info)
            self.assertEqual([r["round"] for r in check["drafts"]],[2,3])
            self.assertEqual((check["baseline"],check["selected"]),(2,3))
            self.assertEqual(check["delta"],dict(primary=9.0,holdout=-6.0))
            self.assertEqual(check["separate_bands"],["gap_fraction"])
            self.assertIn("相反",check["comparison"])
            self.assertIn("missing",self.command("status",holdout=extra[:4])["holdout"])
            self.assertEqual(log.read_bytes(),snapshot)
            self.assertEqual(self.command("finish")["selected"],3)

    def test_holdout_compares_close_rounds_after_an_error_with_no_rerank(self):
        refs=[self.pic("ref"+str(i),i) for i in range(3,8)]
        extra=[self.pic("other"+str(i),i) for i in range(8,13)]
        original=session.inspect_file
        def inspect(path,paper,**kwargs):
            digest,_=original(path,paper,**kwargs)
            with Image.open(path) as im:
                value=im.getpixel((1,40))
            fraction=.3 if 8<=value<=12 else (.21 if value==14 else .2)
            return digest,np.array([.06,.45,.15,fraction])
        with patch.object(session,"inspect_file",side_effect=inspect):
            self.command("start",reference=refs,limit=4)
            self.command("rate",error="漏字",checked=False,scores=None,notes=None)
            self.command("rate",image=self.pic("first",17))
            self.command("rate",image=self.pic("next",14))
            # The top two are not necessarily the first and last correct drafts.
            self.command("rate",image=self.pic("other",15),scores=["66654","444","xxx","54"])
            before=self.command("status")
            saved=(self.page/"review.json").read_bytes()
            info=self.command("status",holdout=extra)
            check=info.pop("holdout")
            self.assertEqual(before,info)
            self.assertEqual((check["baseline"],check["selected"]),(2,2))
            self.assertNotIn("delta",check)
            self.assertNotIn("near_pair",self.command("status",holdout=extra[:4])["holdout"])
            pair=check["near_pair"]
            self.assertEqual((pair["selected"],pair["alternate"]),(2,3))
            self.assertNotIn("leave_one_out",info["near_tie"])
            self.assertEqual(pair["delta"],dict(primary=.9,holdout=-.6))
            self.assertIn("随参考页改变",pair["comparison"])
            self.assertEqual((self.page/"review.json").read_bytes(),saved)
            self.assertEqual(self.command("finish")["selected"],2)

    def test_close_spacing_preserves_ties_absence_and_lower_score(self):
        pair=dict(selected=5,alternate=3)
        for v,phrase in ((18,"低于"),(22,"持平"),(24,"随参考页改变"),(None,None)):
            rows=[dict(round=3,primary=20,holdout=22),dict(round=5,primary=19,holdout=v)]
            result=session.compare_close_spacing(pair,rows)
            if v is None:
                self.assertIn("missing",result)
                self.assertNotIn("delta",result)
            else:
                self.assertIn(phrase,result["comparison"])
                self.assertEqual(result["delta"]["holdout"],v-22)

    def test_holdout_cannot_reinstate_a_withdrawn_draft_or_fill_points(self):
        self.command("start",limit=2)
        self.command("rate")
        self.command("rate",image=self.pic("extra",3))
        self.command("reject",number=1,error="标点读错")
        pages=[self.pic("hold"+str(i),i) for i in range(4,9)]
        original=session.inspect_file
        def inspect(path,paper,**kwargs):
            digest,_=original(path,paper,**kwargs)
            return digest,np.array([.06,.45,.15,.2])
        with patch.object(session,"inspect_file",side_effect=inspect):
            s=self.command("status",holdout=pages)
            self.assertEqual(s["holdout"]["drafts"],[dict(round=2,primary=None,holdout=25.0)])
            self.assertNotIn("delta",s["holdout"])
            self.assertEqual(s["history"][1]["possible"],60)
            self.assertIsNone(s["history"][1]["parts"].get("疏密"))
            with self.assertRaisesRegex(ValueError,"重复"):
                self.command("status",holdout=[self.candidate])

    def test_mark_limit_and_missing_readback(self):
        self.command("start",target=self.target,marks=0)
        for options in [dict(),dict(readback=self.target,seen_marks=0),
                        dict(readback=self.readback),
                        dict(readback=self.readback,seen_marks=-1),
                        dict(readback=self.readback,seen_marks=0,scores=["78654","444","555","54"])]:
            with self.assertRaises(ValueError):
                self.command("rate",**options)
        self.assertEqual(self.command("status")["action"],"generate")
        r=self.command("rate",readback=self.readback,seen_marks=1)
        self.assertEqual(r["action"],"no_valid_draft")
        self.assertEqual(r["history"][0]["seen_marks"],1)
        with self.assertRaises(ValueError):
            self.command("finish")

    def test_equal_total_cannot_hide_missing_type(self):
        info=self.command("start",marks="1/1/1",limit=2)
        self.assertEqual(info["marks"],3)
        self.assertEqual(info["mark_mix"],[1,1,1])
        with self.assertRaises(ValueError):
            self.command("rate",seen_marks="3")
        state=self.command("rate",seen_marks="2/1/0")
        self.assertEqual(state["action"],"repair")
        self.assertEqual(state["history"][0]["seen_mix"],[2,1,0])
        self.assertIn("符号",state["change"])
        state=self.command("rate",image=self.pic("second",4),seen_marks="1/1/1")
        self.assertEqual(state["best"],2)
        self.assertEqual(self.command("finish")["score"]["seen_mix"],[1,1,1])

    def test_space_review_never_consumes_or_accepts_a_draft(self):
        self.command("start",target=self.target,marks=0)
        self.readback.write_text("3. 解 x₁=−2.5m",encoding="utf8")
        log=self.page/"review.json"
        previous=log.read_bytes()
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "仅有空格差异"):
                self.command("rate",readback=self.readback,seen_marks=0)
            self.assertEqual(previous,log.read_bytes())
            self.assertFalse(list(self.page.glob("draft-*")))
        with self.assertRaises(ValueError):
            self.command("finish")
        self.readback.write_text("3.解x₁=−2.5 m",encoding="utf8")
        r=self.command("rate",readback=self.readback,seen_marks=0)
        self.assertEqual(len(r["history"]),1)
        self.assertTrue(r["history"][0]["transcript_match"])
        self.assertEqual(self.command("finish")["selected"],1)

    def test_space_review_can_confirm_an_actual_error(self):
        self.target.write_text("ab cd 1 23",encoding="utf8")
        self.command("start",target=self.target)
        for text in ["abcd 1 23","ab cd 12 3","a b cd 1 23"]:
            self.readback.write_text(text,encoding="utf8")
            with self.assertRaisesRegex(ValueError, "仅有空格差异"):
                self.command("rate",readback=self.readback)
        state=self.command("rate",checked=False,error="第一行把一个词拆为两个词",
                           notes=None,scores=None)
        self.assertEqual(state["action"],"no_valid_draft")
        self.assertNotIn("earned",state["history"][0])

    def test_mark_mismatch_takes_precedence_over_space_review(self):
        self.command("start",target=self.target,marks="1/1/1",limit=2)
        self.readback.write_text("3.解x₁=−2.5m",encoding="utf8")
        for i,mix in enumerate(["0/1/1","1/2/0"]):
            state=self.command("rate",readback=self.readback,seen_marks=mix,
                               image=self.pic("new"+str(i),i+5))
            row=state["history"][-1]
            self.assertFalse(row["transcript_match"])
            self.assertIn("符号",row["error"])
            self.assertNotIn("earned",row)

    def test_only_spaces_can_trigger_a_reread(self):
        self.command("start",target=self.target,marks=0)
        self.readback.write_text("3.解x₁=2.5m",encoding="utf8")
        state=self.command("rate",readback=self.readback,seen_marks=0)
        self.assertEqual(state["action"],"no_valid_draft")
        self.assertIn("−",state["history"][0]["error"])

    def test_wrong_text_blocked_then_copy_verified(self):
        self.command("start",target=self.target,marks=0,limit=2)
        self.target.write_text("changed source file",encoding="utf8")
        mistake=self.base/"mistake.txt"
        mistake.write_text("3. 解 x₁=2.5 m",encoding="utf8")
        r=self.command("rate",readback=mistake,seen_marks=0)
        self.assertEqual(r["action"], "repair")
        self.assertIn("−",r["change"])
        self.assertFalse(r["history"][0]["transcript_match"])
        with self.assertRaises(ValueError):
            self.command("finish")
        good=self.pic("fixed",7)
        r=self.command("rate",readback=self.readback,seen_marks=0,image=good)
        self.assertEqual(r["history"][1]["possible"],60)
        self.assertTrue(r["history"][1]["transcript_match"])
        out=self.command("finish")
        self.assertEqual(out["selected"],2)
        self.assertEqual(Path(out["output"]).read_bytes(),good.read_bytes())

    def test_reencoded_identical_pixels_never_add_evidence(self):
        ref2=self.pic("same visual content",1)
        self.assertNotEqual(self.ref.read_bytes(),ref2.read_bytes())
        info=self.command("start",limit=2,reference=[self.ref,ref2])
        self.assertEqual(info["references"],1)
        with self.assertRaises(ValueError):
            self.command("rate",image=ref2)
        self.command("rate")
        with self.assertRaises(ValueError):
            self.command("rate",image=self.pic("same draft",2))
        self.assertEqual(len(self.command("status")["history"]),1)

    def test_equal_scores_keep_one_export_and_both_records(self):
        self.command("start",target=self.target,marks=0,limit=2)
        second=self.pic("second",9)
        self.command("rate",readback=self.readback,seen_marks=0)
        result=self.command("rate",image=second,readback=self.readback,seen_marks=0)
        log=self.page/"review.json"
        prev=log.read_bytes()
        pair=self.command("status")["near_tie"]
        self.assertEqual(pair,result["near_tie"])
        self.assertEqual((pair["selected"],pair["alternate"],pair["margin"]),(1,2,0))
        self.assertEqual(Path(pair["alternate_file"]).read_bytes(),second.read_bytes())
        out=self.command("finish")
        self.assertEqual(out["near_tie"],pair)
        self.assertEqual(Path(out["output"]).read_bytes(),self.candidate.read_bytes())
        self.assertEqual(prev,log.read_bytes())
        self.assertNotIn("near_tie",self.command("reject",number=2,error="旧文字未擦掉"))

    def test_manual_dedup_and_focus_remain_available_without_spacing(self):
        duplicate=self.pic("metadata changed",1)
        r=self.command("start",paper="manual",reference=[self.ref,duplicate],softness=self.ref)
        self.assertEqual((r["references"],r["usable_references"]),(1,0))
        with self.assertRaises(ValueError):
            self.command("rate",image=duplicate)
        checked=self.command("rate")
        self.assertEqual(checked["focus"]["observed"],[None,None,None])
        self.assertNotIn("spacing",checked["history"][0])

    def test_cursive_lines_survive_without_gaps(self):
        paper=np.full((920,920),230,dtype=np.uint8)
        for y in range(90,720,63):
            for x in range(80,800,94):
                paper[y:y+22,x:x+44]=25
        page=self.base/"joined.png"
        Image.fromarray(paper).save(page)
        r=self.command("start",paper="plain",reference=[page],aspect=.7,
                       first=10,last=93,lines=5,sample_marks=4,written_lines=6.)
        self.assertEqual(r["usable_references"],0)
        self.assertEqual(r["unruled"]["samples"],1)
        self.assertGreater(r["s_marks"]["reference_lines"],5)
        self.assertIn("短缝不足",r["layout"]["check"])
        self.assertNotIn("band",r)

    def test_unmeasurable_mark_rate_is_not_a_clean_page(self):
        with self.assertRaises(ValueError):
            self.command("start",sample_marks=0,written_lines=8.)
        self.assertFalse(self.page.exists())

    def test_zero_rate_and_numberless_target_block_points_before_saving(self):
        paper=np.full((920,920),230,dtype=np.uint8)
        for y in range(90,720,63):
            for x in range(80,800,94):
                paper[y:y+22,x:x+44]=25
        page=self.base/"sample.png"
        Image.fromarray(paper).save(page)
        for f in [self.target,self.readback]:
            f.write_text("山边的风。",encoding="utf8")
        r=self.command("start",paper="plain",reference=[page],target=self.target,
                       sample_marks=1,written_lines=1.)
        self.assertEqual(r["s_marks"]["suggested"],0)
        for form,marks in [("78654","xxx"),("78x54","555")]:
            with self.assertRaises(ValueError):
                self.command("rate",readback=self.readback,scores=[form,"444",marks,"54"])
        self.assertEqual(self.command("status")["action"],"generate")
        self.assertFalse(list(self.page.glob("draft-*")))
        state=self.command("rate",readback=self.readback,scores=["78x54","444","xxx","54"])
        self.assertEqual(state["history"][0]["possible"],53)
        self.assertEqual(self.command("finish")["selected"],1)

    def test_no_false_pass_if_record_loses_readback(self):
        self.command("start",target=self.target)
        self.command("rate",readback=self.readback)
        state=self.page/"review.json"
        data=json.loads(state.read_text(encoding="utf8"))
        del data["rounds"][0]["transcript_match"]
        state.write_text(json.dumps(data),encoding="utf8")
        with self.assertRaises(ValueError):
            self.command("finish")

    def test_late_rejection_falls_back_keeps_proof_and_never_overwrites_exports(self):
        self.command("start",target=self.target,limit=2,marks=0)
        self.command("rate",readback=self.readback,seen_marks=0)
        other=self.pic("second",3)
        self.command("rate",image=other,readback=self.readback,seen_marks=0,
                     scores=["88654","555","xxx","55"])
        issued=self.command("finish")
        self.assertEqual(issued["selected"],2)
        before=session.load(self.page)["rounds"][1]
        corrected=self.base/"fresh reading.txt"
        corrected.write_text("3.解 x = −2.5 m",encoding="utf8")
        r=self.command("reject",number=2,error="第 1 行漏了角标",readback=corrected)
        self.assertEqual((r["best"],r["rejected_round"],r["action"]),(1,2,"keep_best"))
        self.assertTrue(r["history"][1]["withdrawn"])
        self.assertFalse(r["history"][1]["transcript_match"])
        self.assertNotIn("earned",r["history"][1])
        after=session.load(self.page)["rounds"]
        self.assertEqual(len(after),2)
        self.assertEqual(after[1]["prior_review"],before)
        self.assertEqual(len(self.command("status")["history"]),2)
        with self.assertRaises(ValueError):
            self.command("finish")
        self.assertEqual(Path(issued["output"]).read_bytes(),other.read_bytes())
        fixed=self.command("finish",output=self.base/"corrected.png")
        self.assertEqual(Path(fixed["output"]).read_bytes(),self.candidate.read_bytes())
        self.assertEqual(self.command("reject",number=1,error="页脚误读")["action"],"no_valid_draft")
        with self.assertRaises(ValueError):
            self.command("finish",output=self.base/"bad.png")

    def test_late_rejection_validates_evidence_and_restores_repair(self):
        self.command("start",target=self.target,limit=2,marks=0)
        self.command("rate",readback=self.readback,seen_marks=0)
        snapshot=(self.page/"review.json").read_bytes()
        for kw in [dict(number=0),dict(number=-1),dict(number=2),dict(error=" "),
                   dict(readback=self.target),dict(readback=self.readback)]:
            args=dict(number=1,error="错字")
            args.update(kw)
            with self.assertRaises(ValueError):
                self.command("reject",**args)
            self.assertEqual((self.page/"review.json").read_bytes(),snapshot)
        result=self.command("reject",number=1,error="上面有多余笔画")
        self.assertEqual(result["action"],"repair")
        self.assertIsNone(result["best"])
        with self.assertRaises(ValueError):
            self.command("reject",number=1,error="重复")
        self.assertEqual(self.command("rate",readback=self.readback,seen_marks=0,
                                      image=self.pic("fixed",4))["best"],2)

    def test_pending_and_previously_failed_reviews_cannot_be_rejected(self):
        draft=dict(file="earlier.png",sha256="example",checks=[True]*3)
        job=dict(rounds=[draft],pending={})
        with self.assertRaises(ValueError):
            session.reject_review(job,1,"bad mark")
        del job["pending"]
        draft["recheck"]=dict(checks=[False]*3,error="already rejected")
        with self.assertRaises(ValueError):
            session.reject_review(job,1,"already invalid")
        draft["recheck"]=dict(checks=[True]*3)
        session.reject_review(job,1,"late reading")
        self.assertEqual(job["rounds"][0]["prior_review"]["recheck"],draft["recheck"])


if __name__ == "__main__":
    unittest.main()
