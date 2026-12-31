"""Run with python -B -m unittest discover -s tests. No handwriting fixtures."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review
import session
from measure_page import overlap_lines, dotted_position, ink_mask

CENTER = np.array([0.06, 0.5, 0.15, 0.25])


def graded(file, loss=0):
    scores = [list(v) for v in review.MAXIMA]
    scores[0][0] -= loss
    return dict(file=file, checks=[True] * 3, visual=scores, notes=["line A", "line B", "mark C", "light D"])


class ReviewPolicy(unittest.TestCase):
    def test_no_gesture_points_when_sample_rate_rounds_to_zero(self):
        page = graded("draft")
        job = dict(paper="plain", references=[str(i) for i in range(6)], rounds=[page],
                   initial=dict(s_marks=dict(sample_marks=1, suggested=0)))
        def run():
            return review.review(job, Path(), reader=lambda path, paper: (path.name, CENTER))
        with self.assertRaisesRegex(ValueError, "零改笔"):
            run()
        page["visual"][2] = [None]*3
        page["recheck"] = graded("draft")
        with self.assertRaisesRegex(ValueError, "零改笔"):
            run()
        page["recheck"]["visual"][2] = [None]*3
        result = run()
        self.assertEqual(result["history"][0]["possible"], 85)
        self.assertFalse(result["history"][0]["eligible"])
        self.assertNotEqual(result["action"], "pass")

    def test_visible_numbers_need_real_evidence_in_locked_text(self):
        page = graded("draft")
        page["transcript_match"] = True
        job = dict(paper="plain", references=[str(i) for i in range(6)], rounds=[page],
                   target=dict(text="Der See ist still."))
        def run():
            return review.review(job, Path(), reader=lambda path, paper: (path.name, CENTER))
        with self.assertRaisesRegex(ValueError, "数字"):
            run()
        page["visual"][0][2] = None
        self.assertEqual(run()["history"][0]["possible"], 93)
        page["visual"][0][2] = 5
        for text in ["x₂", "３", "½", "四", "第①题", "2+2"]:
            job["target"]["text"] = text
            with self.subTest(text=text):
                self.assertEqual(run()["history"][0]["possible"], 100)

    def test_blue_body_is_opt_in_and_avoids_unsigned_wraparound(self):
        pixels = np.full((80, 80, 3), 255, dtype=np.uint8)
        pixels[1:5] = [16, 60, 175]
        pixels[6:8] = [232, 45, 30]
        pixels[8] = [30, 30, 30]
        previous = pixels.copy()
        guide = {}
        all_ink = ink_mask(pixels,"plain")
        blue = ink_mask(pixels,"plain-blue",guide)
        self.assertEqual((all_ink.sum(), blue.sum()), (560,320))
        self.assertEqual(guide["blue_share"],.571)
        self.assertFalse(blue[6:].any())
        np.testing.assert_array_equal(pixels,previous)
        for bad in [pixels[:,:,1], pixels[5:], np.full_like(pixels,255)]:
            with self.assertRaises(ValueError):
                ink_mask(bad,"plain-blue")
        row = CENTER * [1.3,1,1,1]
        self.assertEqual(review.gap_change(row,[CENTER]*5,"plain-blue"),
                         review.gap_change(row,[CENTER]*5,"plain"))

    def test_layout_uses_width_and_real_dotted_clearance(self):
        g = session.layout_guide(CENTER,2/3,1,20.,80.,13)
        self.assertEqual(g["first_pairs_pct"],[[16.,20.],[22.,26.]])
        self.assertEqual((g["capacity"],g["pages"],g["last_written_pct"]),(11,2,80.))
        p = session.layout_guide(CENTER,None,.75,20.,80.,8)
        self.assertEqual(p["pitch_pct"],4.5)
        self.assertNotIn("first_pairs_pct",p)
        self.assertIn("check",session.layout_guide(CENTER,.67,1,2.,80.,1))

    def test_dotted_guides_must_repeat_between_solid_lines(self):
        rows = np.full((7,101), .14)
        rows[0,7] = 3.
        self.assertIsNone(dotted_position(rows))
        rows[1:,66] = .95
        self.assertEqual(dotted_position(rows),.66)
        rows[:,7] = 1.5
        self.assertEqual(dotted_position(rows),.07)
        self.assertIsNone(dotted_position(rows[:2]))

    def evaluate(self, rounds, count=5, limit=5, row=CENTER):
        job = dict(paper="ruled", limit=limit, references=[str(i) for i in range(count)], rounds=rounds)
        def inspect(path, paper):
            return str(path), CENTER if path.name.isdigit() else row
        with patch.object(review, "inspect_file", side_effect=inspect):
            return review.review(job, Path())

    def test_close_scores_only_compare_valid_like_for_like_finals(self):
        a=graded("a",6)
        b=graded("b",7)
        self.assertNotIn("near_tie",self.evaluate([a,b],limit=2))
        b["visual"][0][0]+=1
        self.assertNotIn("near_tie",self.evaluate([a,b]))
        result=self.evaluate([a,b],limit=2)
        self.assertEqual(result["near_tie"]["delta"],{})
        self.assertEqual(result["best"],1)
        b["recheck"]=dict(checks=[True,True,False],error="bad mark")
        self.assertNotIn("near_tie",self.evaluate([a,b],limit=2))
        self.assertNotIn("near_tie",self.evaluate([graded("c"),graded("d")],limit=2))

    def test_small_margin_shows_offsets_without_altering_ranking(self):
        best=dict(round=4,possible=85,earned=72.08,parts={"墨":8,"布局":12,"改笔":None})
        peer=dict(round=1,possible=85,earned=71.92,parts={"墨":9,"布局":11,"改笔":None})
        others=[dict(round=2,error="wrong"),dict(round=3,possible=60,earned=60)]
        history=[peer,*others,best]
        before=copy.deepcopy(history)
        result=review.near_tie(best,history)
        self.assertEqual((result["alternate"],result["margin"]),(1,.16))
        self.assertEqual(result["delta"],{"墨":-1,"布局":1})
        self.assertEqual(history,before)
        self.assertIsNone(review.near_tie(best,[dict(peer,possible=100),*others,best]))

    def test_recheck_must_pass_and_uses_group_minima(self):
        page = graded("page", 5)
        self.assertEqual(self.evaluate([page], limit=1)["action"], "recheck")
        page["recheck"] = graded("page", 5)
        self.assertEqual(self.evaluate([page], limit=1)["action"], "pass")
        page["recheck"] = graded("page", 3)
        page["recheck"]["visual"][1][1] -= 1
        self.assertEqual(self.evaluate([page])["history"][0]["earned"], 94)
        self.assertEqual(self.evaluate([page])["action"], "revise")
        page["recheck"] = {"checks": [False, True, True], "error": "lost exponent"}
        self.assertEqual(self.evaluate([page])["action"], "repair")

    def test_no_rounding_into_pass(self):
        result = self.evaluate([graded("page", 5)], row=CENTER + [0, 0, 0, 0.00001])
        self.assertFalse(result["history"][0]["eligible"])
        self.assertEqual(result["action"], "revise")

    def test_missing_evidence_never_scaled_up(self):
        page = graded("page")
        for count in (1,4):
            row = self.evaluate([page], count=count, row=CENTER * 1.25)["history"][0]
            self.assertEqual(row["possible"],75)
            self.assertNotIn("疏密",row["parts"])
            self.assertTrue(row["trend_only"]["hints"])
        page["visual"][2] = [None] * 3
        result = self.evaluate([page])
        self.assertEqual(result["history"][0]["possible"], 85)
        self.assertIsNone(result["history"][0]["parts"]["改笔"])
        self.assertEqual(result["action"], "insufficient_evidence")
        with self.assertRaises(ValueError):
            self.evaluate([page, graded("other")])

    def test_two_failures_restore_correct_best(self):
        rows = [graded("first", 8), graded("second", 6), graded("third", 7)]
        result = self.evaluate(rows)
        self.assertEqual((result["restore"],result["stale"]), (2,1))
        self.assertEqual(result["failed_change"], {"字形": 1})
        rows.append(dict(file="fourth", checks=[False]*3, error="missing decimal"))
        result = self.evaluate(rows)
        self.assertEqual((result["action"], result["best"]), ("keep_best", 2))
        self.assertEqual(self.evaluate([rows[-1]], limit=1)["action"], "no_valid_draft")

    def test_coupled_small_and_loose(self):
        row = np.array([.06, .42, .2, .32])
        result = self.evaluate([graded("page")], row=row)
        R = result["history"][0]
        self.assertLess(R["parts"]["疏密"],20)
        self.assertEqual(len(R["spacing"]["hints"]),2)
        self.assertEqual(R["spacing"]["delta_pct"],[0,-16,33.3,28])
        self.assertEqual(result["category"], "疏密")

    def test_crossing_a_band_is_advice_only(self):
        a = dict(spacing=dict(values=[.06, .44, .21, .3]))
        b = dict(spacing=dict(values=[.06, .62, .17, .25]))
        self.assertEqual(review.crossing_note(a,b,[CENTER]*5), ["字身占行高"])
        self.assertFalse(review.crossing_note({},b,[]))

    def test_invalid_or_reused_inputs(self):
        a = graded("a")
        bad = copy.deepcopy(a)
        bad["checks"][1] = 1
        for rows in ([a, a], [graded("0")], [bad], [graded("a", -1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.evaluate(rows)


class PageSession(unittest.TestCase):
    """Only mock image decoding. Verify real on-disk copies and state transitions."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "私有 page 1"
        self.refs = [self.root / str(i) for i in range(5)]
        for p in self.refs:
            p.write_bytes(p.name.encode())
        self.src = self.root / "tool.png"
        self.out = self.root / "out" / "test.png"
        def inspect(p, paper, **kwargs):
            return hashlib.sha256(p.read_bytes()).digest(), CENTER
        decoder = MagicMock()
        decoder.__enter__.return_value.format = "PNG"
        for mock in (patch.object(session.Image, "open", return_value=decoder),
                     patch.object(session, "inspect_file", side_effect=inspect),
                     patch.object(review, "inspect_file", side_effect=inspect)):
            mock.start()
            self.addCleanup(mock.stop)

    def run_cmd(self, command, **options):
        args = dict(folder=self.folder, command=command, paper="ruled", reference=self.refs,
                    limit=5, image=self.src, output=self.out, error=None, checked=True,
                    scores=["69764", "455", "454", "44"], notes=["a","b","c","d"])
        args.update(options)
        return session.process(SimpleNamespace(**args))

    def test_file_reuse_rollback_and_export_guard(self):
        self.run_cmd("start", limit=2)
        with self.assertRaises(ValueError):
            self.run_cmd("start")
        self.src.write_bytes(b"correct")
        self.assertEqual(self.run_cmd("rate")["action"],"revise")
        with self.assertRaises(ValueError):
            self.run_cmd("finish")
        with self.assertRaises(ValueError):
            self.run_cmd("rate")
        self.assertFalse(self.out.exists())
        self.src.write_bytes(b"later")
        r = self.run_cmd("rate", scores=["59764", "455", "454", "44"])
        self.assertEqual((r["best"], r["action"]), (1,"keep_best"))
        self.assertEqual(self.run_cmd("finish")["selected"],1)
        self.assertEqual(self.out.read_bytes(), b"correct")
        self.out.write_bytes(b"somebody else's file")
        with self.assertRaises(ValueError):
            self.run_cmd("finish")
        self.assertEqual(self.out.read_bytes(), b"somebody else's file")
        Path(r["best_file"]).write_bytes(b"modified")
        with self.assertRaises(ValueError):
            self.run_cmd("status")

    def test_resume_before_first_draft_preserves_measurements(self):
        for bad in [dict(aspect=1),dict(aspect=0,first=20,last=90,lines=6),
                    dict(aspect=1,first=90,last=80,lines=6)]:
            with self.assertRaises(ValueError):
                self.run_cmd("start",**bad)
        summary=self.run_cmd("start",aspect=1,first=20.,last=90.,lines=6)
        restored=self.run_cmd("status")
        self.assertEqual(restored["action"],"generate")
        for key in ["layout","median","band","metrics","usable_references"]:
            self.assertEqual(summary[key],restored[key])
        self.assertEqual(restored["layout"]["last_written_pct"],50.)

    def test_dotted_repair_never_uses_wrong_spacing_as_target(self):
        self.src.write_bytes(b"crowded dots")
        def hints(p, paper, guide=None, **kwargs):
            bad = p.suffix == ".png"
            if guide is not None:
                guide["dot_from_base"] = .08 if bad else .67
                if bad:
                    guide["warning"] = "dots almost on baseline"
            return hashlib.sha256(p.read_bytes()).digest(), None if bad else CENTER
        with patch.object(session,"inspect_file",side_effect=hints):
            self.run_cmd("start",paper="dotted",aspect=1,first=20,last=88,lines=6)
            r=self.run_cmd("rate")
            self.assertEqual(r["action"],"revise")
            self.assertEqual(r["target_guide"]["dot_from_base"],.67)
            self.assertEqual(r["evidence"]["dot_from_base"],.08)
            self.assertEqual(r["layout"]["first_pairs_pct"][0],[15.98,20])
            self.assertEqual(r["history"][0]["possible"],75)

    def test_recheck_same_image_before_export(self):
        self.run_cmd("start", limit=1)
        self.src.write_bytes(b"candidate")
        marks = ["89764","555","555","55"]
        self.assertEqual(self.run_cmd("rate", scores=marks)["action"], "recheck")
        for cmd in ("finish", "rate"):
            with self.assertRaises(ValueError):
                self.run_cmd(cmd)
        self.assertEqual(self.run_cmd("recheck", scores=marks)["action"], "pass")
        self.assertEqual(self.run_cmd("finish")["rounds"],1)

    def test_matching_rows_must_be_distinct(self):
        rng = np.random.default_rng(51)
        a, b, c, d = rng.random((4,4,96))
        ref = [(.23,a), (.55,b)]
        self.assertEqual(overlap_lines([(.23,a),(.5,a)],ref),[])
        self.assertEqual(overlap_lines([(.21,c),(.54,d)],ref),[])
        rows = overlap_lines([(.22,np.roll(a,1,axis=1)),(.57,b)], ref)
        self.assertEqual(rows, [{"draft_y_pct":22., "source_y_pct":23.},
                                {"draft_y_pct":57., "source_y_pct":55.}])

    def test_position_cues_are_page_relative_and_skip_short_or_plain(self):
        source = [(i, 8, CENTER, [.05,.14,i*.04,.11*i]) for i in range(8)]
        high = [(i, 8, CENTER, [.061,.22,.1,.5]) for i in range(8)]
        self.assertIsNone(session.writing_cues([source[:4]]))
        self.assertIsNone(session.writing_cues([source], [(0,8,CENTER,None)]*8))
        result = session.writing_cues([source,source[:3]],high)
        self.assertEqual(result["samples"],1)
        self.assertEqual(result["median"]["字脚离线"],.14)
        self.assertEqual(result["observed"]["字脚离线"],.22)
        self.assertEqual(len(result["hints"]),4)
        self.assertEqual(session.writing_cues([source],source)["hints"],[])

    def test_copy_warning_blocks_delivery_and_remembers_rejection(self):
        self.run_cmd("start",limit=2)
        self.src.write_bytes(b"old text")
        with patch.object(session.PageData,"overlaps",return_value=[{"reference":2}]):
            self.assertEqual(self.run_cmd("rate")["action"],"verify_overlap")
        self.assertEqual(self.run_cmd("status")["matches"],[{"reference":2}])
        for cmd in ("finish","rate","recheck"):
            with self.assertRaises(ValueError):
                self.run_cmd(cmd)
        r = self.run_cmd("confirm",error="Old question in top rows")
        self.assertEqual((r["action"],len(r["history"])),("repair",1))
        self.src.write_bytes(b"corrected")
        self.assertEqual(self.run_cmd("rate")["best"],2)
        self.assertEqual(self.run_cmd("finish")["rounds"],2)

    def test_authorized_transcription_is_not_rejected(self):
        self.run_cmd("start",limit=1)
        self.src.write_bytes(b"requested matching lines")
        with patch.object(session.PageData,"overlaps",return_value=[{"reference":1}]):
            self.assertEqual(self.run_cmd("rate")["action"],"verify_overlap")
        with self.assertRaises(ValueError):
            self.run_cmd("confirm",expected="   ")
        self.assertEqual(self.run_cmd("confirm",expected="Both lines requested")["best"],1)
        self.assertEqual(self.run_cmd("finish")["rounds"],1)

    def test_invalid_drafts_recorded_and_originals_locked(self):
        self.run_cmd("start")
        self.src.write_bytes(b"0")
        with self.assertRaises(ValueError):
            self.run_cmd("rate")
        self.src.write_bytes(b"mistake")
        error = dict(error="line 3, missing sign", checked=False, scores=None, notes=None)
        self.assertEqual(self.run_cmd("rate", **error)["action"], "repair")
        self.src.write_bytes(b"fix")
        self.assertEqual(self.run_cmd("rate")["best"],2)
        self.refs[0].write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_cmd("status")
        data = json.loads((self.folder / "review.json").read_text(encoding="utf8"))
        self.assertEqual(len(data["rounds"]),2)


if __name__ == "__main__":
    unittest.main()
