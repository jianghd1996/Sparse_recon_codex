import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_test_photo_zoom_inserts as m


class PhotoZoomInsertsTest(unittest.TestCase):
    def test_five_segments_and_original_photo_anchors(self):
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)/'scene';case.mkdir()
            imgs = case/'image';imgs.mkdir()
            clips = Path(temp)/'clips';clips.mkdir()
            hw = (48,64)
            names = [n+'.jpg' for n in m.NAMES]
            originals = []
            for i,name in enumerate(m.NAMES):
                photo = np.full((*hw,3),[50+40*i,70,80],np.uint8)
                originals.append(photo)
                cv2.imwrite(str(imgs/(name+'.jpg')),cv2.cvtColor(photo,cv2.COLOR_RGB2BGR))
                writer = cv2.VideoWriter(str(clips/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),8,(64,48))
                self.assertTrue(writer.isOpened())
                for _ in range(4):
                    writer.write(np.full((*hw,3),160,np.uint8))
                writer.release()
            stats = dict(input_names=names,input_hw={n:list(hw) for n in names},
                         extrinsics=[np.c_[np.eye(3),np.zeros(3)].tolist()]*3,
                         intrinsics_native=[[[60*(i+1),0,31.5],[0,60*(i+1),23.5],[0,0,1]] for i in range(3)])
            cached = case/'depth_pointcloud';cached.mkdir()
            (cached/'pointcloud_stats.json').write_text(json.dumps(stats))
            report = m.render_case(case,clips,dict(fps=8,zoom_seconds=.5,join_seconds=.125,blend_device='cpu'))
            self.assertEqual([r['type'] for r in report['segments']],['orbit','photo_zoom','orbit','photo_zoom','orbit'])
            self.assertEqual([r['lens'] for r in report['segments'] if r['type']=='orbit'],list(m.NAMES))
            self.assertEqual(report['frames'],20)
            cap = cv2.VideoCapture(report['output']);frames = []
            while True:
                ok,bgr = cap.read()
                if not ok: break
                frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            cap.release()
            self.assertEqual(len(frames),20)
            for index,photo in [(0,0),(3,0),(4,0),(7,1),(8,1),(11,1),(12,1),(15,2),(16,2),(19,2)]:
                self.assertLess(np.abs(frames[index].astype(float)-originals[photo]).mean(),6.)
            self.assertTrue((case/'photo_zoom_inserts/run_report.json').is_file())

    def test_fit_keeps_aspect_with_padding(self):
        im = np.full((30,10,3),255,np.uint8)
        out = m.fit_frame(im,(30,40))
        self.assertEqual(out.shape,(30,40,3))
        self.assertTrue((out[:,15:25]==255).all())
        self.assertTrue((out[:,:15]==0).all())
