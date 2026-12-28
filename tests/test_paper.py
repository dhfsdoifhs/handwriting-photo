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
            self.assertEqual(guide["checked_intervals"],11)
            self.assertAlmostEqual(guide["dot_from_base"],.66,delta=.04)
            np.testing.assert_array_equal(data,orig)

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
