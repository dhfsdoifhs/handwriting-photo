"""Synthetic ruling checks and page-level verification before export."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import measure_page as m
import page_checks as pc
import session


def sheet(top=True, bottom=True, dots=True, extra=1):
    ink = np.zeros((900,900), bool)
    for y in range(130, 791, 60):
        ink[y:y+2, 50:-50] = True
        if dots and y > 130:
            ink[y-40:y-38, 50:-50:3] = True
    if top:
        ink[125:127,50:-50] = True
    if bottom:
        ink[795:797,50:-50] = True
    ink[30:42,116:140] = True
    ink[32:40,256:256+extra] = True
    return ink


class RuleChecks(unittest.TestCase):
    def test_upper_header_does_not_turn_print_into_word_gaps(self):
        data=sheet()
        data[157:181,300:320]=True
        original=data.copy()
        edges=np.linspace(103,796,33).astype(int)
        fixed=(edges,[np.full(32,y) for y in [125,*range(190,791,60)]],60)
        guide={}
        _,_,(ink,_)=next(m.ruled_rows(data,True,guide,fixed))
        self.assertIn("top",guide["double_borders"])
        active=ink.sum(0)>=2
        self.assertEqual(active.sum(),20)
        self.assertTrue(active[197:217].all())
        np.testing.assert_array_equal(data,original)

    def test_short_outer_expressions_are_observations_only(self):
        data=sheet()
        for y in range(250,670,60):
            data[y-34:y-7,210:450:16]=True
            data[y-34:y-7,211:451:16]=True
            data[y-34:y-7,212:452:16]=True
        def read(ink):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"sample.png"
                Image.fromarray(np.where(ink,10,240).astype(np.uint8)).save(path)
                g={}
                n,metrics=m.measure(path,"dotted",[],guide=g)
                return n,metrics,g
        n,metrics,base=read(data)
        self.assertNotIn("sparse_rows_pct",base)
        for y in (190,730):
            for x in (340,364,388):
                data[y-34:y-7,x:x+17]=True
        n2,metrics2,guide=read(data)
        self.assertEqual(n,n2)
        np.testing.assert_array_equal(metrics,metrics2)
        self.assertEqual(base["written_pct"],guide["written_pct"])
        placement=pc.layout_check(dict(first_pct=21,last_written_pct=81,pitch_pct=6),guide)
        self.assertEqual(len(placement["edge_candidates_pct"]),2)
        np.testing.assert_allclose(placement["edge_candidates_pct"],[21.1,81.1],atol=.25)
        self.assertIn("不计疏密",placement["edge_note"])

    def test_short_row_hints_require_outer_ink_and_a_valid_grid(self):
        layout=dict(first_pct=20,last_written_pct=78,pitch_pct=6)
        guide=dict(written_pct=[20,26,32,78],sparse_rows_pct=[26,44])
        self.assertNotIn("edge_candidates_pct",pc.layout_check(layout,guide))
        guide["sparse_rows_pct"].extend([14,84])
        self.assertEqual(pc.layout_check(layout,guide)["edge_candidates_pct"],[14,84])
        self.assertIsNone(pc.layout_check(layout,dict(guide,warning="check")))
        self.assertIsNone(pc.layout_check(layout,dict(guide,written_pct=[])))

    def test_blank_double_footer_does_not_become_a_line_of_writing(self):
        data=sheet(bottom=False)
        data[784:786,50:-50]=True
        data[743:745,50:-50:3]=True
        edges=np.linspace(103,796,33).astype(int)
        fixed=(edges,[np.full(32,y) for y in range(130,791,60)],60)
        original=data.copy()
        guide={}
        rows=list(m.ruled_rows(data,True,guide,fixed))
        self.assertEqual(guide["print_only_footer_pct"],87.78)
        self.assertEqual(guide["checked_intervals"],11)
        self.assertFalse(rows[-1][2][0].any())
        self.assertFalse(list(m.ruled_rows(data,True,located=fixed))[-1][2][0].any())
        self.assertTrue(list(m.ruled_rows(data,False,located=fixed))[-1][2][0].any())
        np.testing.assert_array_equal(data,original)
        guide["written_pct"]=[21.1,81.1]
        placement=pc.layout_check(dict(first_pct=21,last_written_pct=81,pitch_pct=6),guide)
        self.assertEqual(placement["last_observed"],81.1)
        self.assertEqual(placement["print_only_footer_pct"],87.78)
        # Even a short entry above the same double line must be retained.
        data[761:779,140:166:6]=True
        guide={}
        written=list(m.ruled_rows(data,True,guide,fixed))
        self.assertNotIn("print_only_footer_pct",guide)
        self.assertTrue(written[-1][2][0].any())

    def test_borders_are_not_thick_bars_or_short_words(self):
        for top, bottom, expected in [(True,True,["top","bottom"]),(False,False,[]),
                                      (True,False,["top"]),(False,True,["bottom"])]:
            data=sheet(top,bottom)
            if not bottom:
                data[791:797,50:-50]=True
                data[784:786,140:420]=True
            orig=data.copy()
            guide={}
            list(m.ruled_rows(data,True,guide))
            self.assertEqual(guide["double_borders"],expected)
            self.assertEqual("grid_pct" in guide,top and bottom)
            self.assertEqual(guide["checked_intervals"],11)
            self.assertAlmostEqual(guide["dot_from_base"],.66,delta=.04)
            np.testing.assert_array_equal(data,orig)

    def test_printed_slots_and_paragraph_break_are_separate(self):
        plan=session.layout_guide([.07,.5],.65,1,20,90,5)
        plan.update(template_rules=17,double_borders=["top","bottom"])
        self.assertEqual(plan["capacity"],11)
        ys=list(range(20,91,7))
        page=dict(grid_pct=ys,written_pct=[20,27,41,48])
        target="1\n2\n   \n3\n4\n"
        self.assertIsNone(pc.grid_check(plan,page,target))
        more=pc.grid_check(plan,dict(page,grid_pct=ys+[97]),target)
        self.assertEqual((more["planned"],more["observed"]),(11,12))
        self.assertNotIn("ink_on_breaks",more)
        page["written_pct"]=[20,27,34,41]
        shifted=pc.grid_check(plan,page,target)
        self.assertEqual(shifted["ink_on_breaks"],[dict(slot=3,y_pct=34)])
        self.assertEqual(shifted["observed"],11)
        # Ignore reflow, uncertain rulings and a short stroke in isolation.
        self.assertIsNone(pc.grid_check(plan,page,"1\n\n2\n3"))
        self.assertIsNone(pc.grid_check(plan,page))
        self.assertIsNone(pc.grid_check(plan,dict(page,warning="ink"),target))
        self.assertIsNone(pc.grid_check(plan,dict(page,grid_pct=[]),target))
        self.assertIsNone(pc.grid_check(dict(plan,pages=2),page,target))
        self.assertIsNone(pc.grid_check(dict(plan,double_borders=["top"]),page,target))
        self.assertIsNone(pc.grid_check(plan,dict(page,written_pct=[20,27],sparse_rows_pct=[34]),target))

    def test_split_or_missing_interval_cannot_confirm_capacity(self):
        data=sheet()
        edges,lines,pitch=m.locate(data)
        for bad in (np.delete(lines,4,axis=0),np.insert(lines,4,lines[3]+30,axis=0)):
            guide={}
            list(m.ruled_rows(data,True,guide,located=(edges,bad,pitch)))
            self.assertIn("dot_from_base",guide)
            self.assertEqual(guide["double_borders"],["top","bottom"])
            self.assertNotIn("grid_pct",guide)

    def test_ink_on_break_is_a_cue_only(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            ref,draft,txt=base/"ref.png",base/"draft.png",base/"body.txt"
            txt.write_text("1\n2\n\n3\n4\n",encoding="utf8")
            seen=base/"readback.txt"
            seen.write_text("1\n2\n3\n4\n",encoding="utf8")
            data=sheet()
            Image.fromarray(np.where(data,25,235).astype(np.uint8)).save(ref)
            for y in range(190,371,60):
                for x in range(130,605,30):
                    data[y-30:y-6,x:x+14]=True
            Image.fromarray(np.where(data,25,235).astype(np.uint8)).save(draft)
            def call(op):
                return session.process(SimpleNamespace(command=op,folder=base/"page",image=draft,
                    limit=1,paper="dotted",reference=[ref],template=ref,lines=5,aspect=1,
                    target=txt,readback=seen,checked=True,error=None,scores=["77643","444","xxx","43"],
                    notes=["check"]*4,output=base/"out.png"))
            self.assertEqual(call("start")["action"],"generate")
            result=call("rate")
            self.assertEqual(result["action"],"keep_best")
            one,=result["history"]
            self.assertEqual(one["grid_check"]["ink_on_breaks"][0]["slot"],3)
            self.assertTrue(one["transcript_match"])
            self.assertNotIn("paper_review",one)
            self.assertEqual(call("status")["history"],result["history"])

    def test_no_spacing_when_dotted_print_unconfirmed(self):
        data=sheet(dots=False)
        guide={}
        with self.assertRaisesRegex(ValueError,"dotted guide"):
            list(m.ruled_rows(data,True,guide))
        self.assertIn("warning",guide)
        self.assertEqual(len(list(m.ruled_rows(data,False))),11)
        self.assertEqual(pc.paper_checks({}, guide),[])
        self.assertEqual(len(pc.paper_checks(dict(paper_guide=dict(dot_from_base=.68)), guide)),1)

    def test_layout_adapts_to_aspect_and_one_spurious_horizontal(self):
        grid = pc.grid_from_rules([100,160,220,280,340,370,400,460,520,580,640,700],60,800,800,1)
        self.assertEqual(grid["detected"],10)
        self.assertEqual(grid["first"],20)
        self.assertAlmostEqual(grid["last"],87.5)
        plan = session.layout_guide([grid["pitch_width"],.5],.65,1,grid["first"],grid["last"],11)
        self.assertEqual((plan["capacity"],plan["pages"]), (10,2))
        self.assertEqual(plan["last_written_pct"],87.5)
        with self.assertRaises(ValueError):
            pc.grid_from_rules([100,160,220,280,340,400],60,800,800,2)

    def test_template_never_contributes_handwriting_or_free_points(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            ref,template=base/"ref.png",base/"sheet.png"
            for path, data in [(ref,sheet(extra=4)),(template,sheet())]:
                Image.fromarray(np.where(data,0,240).astype(np.uint8)).save(path)
            args=SimpleNamespace(limit=1,paper="dotted",reference=[ref],template=template,lines=5,aspect=1)
            job, info=session.start(args)
            self.assertEqual(len(job["references"]),1)
            self.assertEqual(info["usable_references"],0)
            self.assertEqual(info["layout"]["double_borders"],["top","bottom"])
            self.assertNotIn("ink_height_pct",info["layout"])
            self.assertNotIn("median",info)
            self.assertEqual(info["layout"]["capacity"],11)
            args.first=20.
            with self.assertRaises(ValueError):
                session.start(args)

    def test_recheck_missed_footer_and_duplicate_rows_in_one_step(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            ref,draft=base/"sheet.png",base/"no footer.png"
            for path, data in [(ref,sheet()),(draft,sheet(bottom=False))]:
                Image.fromarray(np.where(data,30,240).astype(np.uint8)).save(path)
            def call(op,**kwargs):
                options=dict(folder=base/"page", command=op, image=draft, limit=1, paper="dotted",
                             reference=[ref],template=ref,lines=6,aspect=1,checked=True,error=None,
                             scores=["77643","444","xxx","43"],notes=["observed"]*4,
                             output=base/"final.png")
                options.update(kwargs)
                return session.process(SimpleNamespace(**options))
            self.assertEqual(call("start")["action"],"generate")
            with patch.object(session.PageData,"overlaps",return_value=[dict(reference=1)]):
                result=call("rate")
            self.assertEqual(result["action"],"verify_paper")
            self.assertEqual(result["matches"],[dict(reference=1)])
            self.assertIn("页脚",result["paper_review"][0])
            self.assertEqual(call("status"),result)
            for cmd in ("finish","rate","recheck"):
                with self.assertRaises(ValueError):
                    call(cmd)
            self.assertEqual(call("confirm",error="footer absent")["action"],"no_valid_draft")
            self.assertFalse((base/"final.png").exists())
            other=dict(folder=base/"verified")
            call("start",**other)
            self.assertEqual(call("rate",**other)["action"],"verify_paper")
            result=call("confirm",expected="bottom cropped as requested",**other)
            self.assertIn("verification_note",result["history"][0])
            self.assertEqual(call("finish",**other)["selected"],1)


if __name__ == "__main__":
    unittest.main()
