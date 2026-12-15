"""Exercise actual pipeline branch bodies without importing CUDA/model dependencies."""
import ast
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run_blocks(nodes, scope):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pipeline>", "exec"), scope)


class GeometryOnlyPipelineTest(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((ROOT/"pipeline_service_debug.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SparseRecon")
        self.run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run_sparse_recon")

    def test_no_trajectory_and_no_debug_video_even_when_debug_true(self):
        block = next(n for n in self.run.body if isinstance(n, ast.If) and
                     ast.unparse(n.test) == "self.args.run_DA3")
        captured = {}
        with tempfile.TemporaryDirectory() as temp:
            def infer(args):
                captured["args"] = args
                return None
            args = SimpleNamespace(run_DA3=True, run_gen_video=False, view_num=81,
                                   use_view_extrapolation=False, use_enhance_crop=True)
            obj = SimpleNamespace(args=args, run_DA3=SimpleNamespace(infer=infer), debug=True,
                                  img_path=temp, colmap_path=temp, gs_render_path=temp,
                                  reconstruction_size=(100,80), is_livephoto=False)
            scope = dict(self=obj, dataclass=dataclass, crop_ratio=1,
                         logger=SimpleNamespace(info=lambda *_:None), json=json,
                         os=__import__("os"), _cleanup_cuda=lambda:None)
            run_blocks([block], scope)
            self.assertFalse(captured["args"].render_trajectory)
            self.assertEqual(scope["circle"], 0)
            self.assertEqual(json.loads((Path(temp)/"gen_index.json").read_text()), [0])

    def test_3dgs_uses_only_three_originals(self):
        block = next(n for n in self.run.body if isinstance(n, ast.If) and
                     ast.unparse(n.test) == "self.args.run_3dgs_iter")
        captured = {}
        def reconstruct(**kwargs):
            captured.update(kwargs)
        obj = SimpleNamespace(
            args=SimpleNamespace(run_3dgs_iter=True, run_gen_video=False, use_resize_drop=False),
            save_necessary_only=True, max_frames=80, colmap_path="geometry_recon/sparse/0",
            gen_vid_path="geometry_recon", is_livephoto=False, recon_iter_full=reconstruct)
        scope = dict(self=obj, time=SimpleNamespace(time=lambda:0), Path=Path,
                     append_input_images=lambda *_, **__:3,
                     gt_image_paths=["close.jpg","long.jpg","mid.jpg"],
                     img_extract_path="geometry_recon/image", export_dir="export", mode="scene",
                     circle=0, logger=SimpleNamespace(info=lambda *_:None),
                     torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None)))
        run_blocks([block], scope)
        self.assertEqual(captured["max_frames"], 3)
        self.assertTrue(captured["use_exists_only"])
        self.assertEqual(captured["work_dir"], Path("geometry_recon"))

    def test_run_defaults_disable_all_video_work(self):
        tree = ast.parse((ROOT/"run_test_service.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.If))
        assignment = next(n for n in main.body if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "json_str" for t in n.targets))
        config = json.loads(ast.literal_eval(assignment.value))
        for name in ["run_livephoto", "run_gen_video", "video_warmup", "use_enhance_crop",
                     "use_view_extrapolation"]:
            self.assertFalse(config[name])
        self.assertTrue(config["run_DA3"])
        self.assertFalse(config["run_3dgs_iter"])  # default preview saves the unoptimized fused PLY

    def test_input_staging_includes_close_and_keeps_source_files(self):
        import os
        import shutil
        tree = ast.parse((ROOT/"pipeline_service_debug.py").read_text())
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="SparseRecon")
        init = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="init_recon")
        scope = dict(os=os,shutil=shutil,logger=SimpleNamespace(error=lambda *_:None))
        run_blocks([init],scope)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/"image"
            source.mkdir()
            for name in ["long.jpg","mid.jpg","close.jpg"]:
                (source/name).write_bytes(name.encode())
            obj = SimpleNamespace(args=SimpleNamespace(run_gen_video=False),export_dir=str(Path(temp)/"export"))
            scope["init_recon"](obj,temp)
            self.assertEqual(obj.list_imgs,["long.jpg","mid.jpg","close.jpg"])
            self.assertEqual(sorted(p.name for p in Path(obj.img_path).iterdir()),["close.jpg","long.jpg","mid.jpg"])
            self.assertEqual((source/"close.jpg").read_bytes(),b"close.jpg")
            self.assertEqual(Path(obj.gen_vid_path).name,"geometry_recon_three_lens")


if __name__ == "__main__":
    unittest.main()
