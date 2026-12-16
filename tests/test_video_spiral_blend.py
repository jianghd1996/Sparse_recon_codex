import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'DA3/src'))
v = importlib.import_module('depth_anything_3.utils.video_spiral_blend')


def hzoom(hw,factor):
    h,w = hw
    return np.array([[1/factor,0,(w-1)*(1-1/factor)/2],
                     [0,1/factor,(h-1)*(1-1/factor)/2],[0,0,1.]])


def write_video(path,frames,fps=12):
    h,w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():
        raise RuntimeError('Test MP4 writer unavailable')
    try:
        for rgb in frames:
            writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok,bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


class VideoSpiralBlendTest(unittest.TestCase):
    def test_zoom_path_endpoints_and_mid_lens_are_exact(self):
        hw = (64,80)
        quads = [v.corners(hw),v.project_quad(hzoom(hw,2),hw),v.project_quad(hzoom(hw,4),hw)]
        for progress,index in [(0,0),(.5,1),(1,2)]:
            np.testing.assert_allclose(v.zoom_quad(quads,progress),quads[index],atol=1e-10)
        sizes = [cv2.contourArea(v.zoom_quad(quads,t).astype(np.float32)) for t in np.linspace(0,1,21)]
        self.assertTrue((np.diff(sizes) < 0).all())
        self.assertTrue(all(cv2.isContourConvex(v.zoom_quad(quads,t).astype(np.float32)) for t in np.linspace(0,1,21)))

    def test_camera_velocity_goes_to_zero_at_mid_waypoint(self):
        hw = (120,160)
        quads = [v.project_quad(hzoom(hw,factor),hw) for factor in [1,2,5]]
        eps = 1e-4
        mid = v.zoom_quad(quads,.5)
        for t in [.5-eps,.5+eps]:
            speed = np.linalg.norm(v.zoom_quad(quads,t)-mid)/eps
            self.assertLess(speed,.01)

    def test_alpha_change_bound_and_close_reference_uses_current_mid_composite(self):
        hw = (32,40)
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            for name,color in zip(v.NAMES,[[220,0,0],[0,220,0],[0,0,220]]):
                write_video(case/f'{name}.mp4',[np.full((*hw,3),color,np.uint8)]*9)
            with patch.object(v.PairAligner,'update',return_value=(hzoom(hw,2),dict(method='test'))):
                v.run_spiral_case(case,dict(frames_per_segment=9,zoom_alpha_max_step=.1,flow_max_side=32))
            rows = json.loads((case/'spiral_blending/timeline.json').read_text())
            alphas = np.array([r['layer_opacities'] for r in rows])
            self.assertLessEqual(np.abs(np.diff(alphas,axis=0)).max(),.100001)
            self.assertTrue((alphas[:,1]>0).any())
            self.assertEqual(rows[4]['local_alignment']['close']['reference'],'rendered_long_mid_composite')
            self.assertEqual(rows[4]['local_alignment']['mid']['reference'],'long')

    def test_frame_blend_keeps_close_checkerboard_sharp_and_has_normalized_weights(self):
        hw = (64,80)
        y,x = np.indices(hw)
        checker = np.repeat((((x+y)%2)*255).astype(np.uint8)[:,:,None],3,axis=2)
        images = [np.zeros((*hw,3),np.uint8),np.zeros((*hw,3),np.uint8),checker]
        hs = [np.eye(3),hzoom(hw,2),hzoom(hw,4)]
        rgb,weights,coverage = v.FrameBlender([hw]*3).render(images,hs,v.project_quad(hs[-1],hw),hw)
        np.testing.assert_array_equal(rgb[12:-12,12:-12],checker[12:-12,12:-12])
        np.testing.assert_allclose(weights.sum(2),1.,atol=1e-6)
        self.assertEqual(coverage,1.)

    def test_white_overlap_has_no_dark_feather_seam(self):
        hw = (64,80)
        images = [np.full((*hw,3),255,np.uint8)]*3
        rgb,weights,_ = v.FrameBlender([hw]*3).render(images,[np.eye(3),hzoom(hw,2),hzoom(hw,4)],v.corners(hw),hw)
        np.testing.assert_array_equal(rgb,255)
        self.assertTrue(np.isfinite(weights).all())
        self.assertGreater(((weights[:,:,2] > .01)&(weights[:,:,2] < .99)).sum(),0)

    def test_real_sift_and_tracking_recover_detail_to_wide_mapping(self):
        hw = (192,256)
        rng = np.random.default_rng(43)
        base = rng.integers(0,256,(*hw,3),dtype=np.uint8)
        base = cv2.GaussianBlur(base,(3,3),.6)
        for i in range(20):
            cv2.putText(base,str(i),(int(rng.integers(0,220)),int(rng.integers(20,180))),
                        cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        expected = hzoom(hw,2)
        detail = cv2.warpPerspective(base,np.linalg.inv(expected),(hw[1],hw[0]))
        aligner = v.PairAligner(match_interval=8,max_side=256)
        actual,stats = aligner.update(base,detail,0)
        self.assertIsNotNone(actual,stats)
        self.assertEqual(stats['method'],'sift')
        np.testing.assert_allclose(v.project_quad(actual,hw),v.project_quad(expected,hw),atol=2.)
        moved = cv2.warpAffine(base,np.array([[1.,0,1],[0,1.,0]]),(hw[1],hw[0]))
        detail2 = cv2.warpPerspective(moved,np.linalg.inv(expected),(hw[1],hw[0]))
        actual,stats = aligner.update(moved,detail2,1)
        self.assertEqual(stats['method'],'tracked')
        np.testing.assert_allclose(v.project_quad(actual,hw),v.project_quad(expected,hw),atol=2.)

    def test_similarity_robust_fit_in_native_coordinates(self):
        rng = np.random.default_rng(43)
        base_hw,detail_hw = (360,641),(241,427)
        # Real resize rounding differs across the two axes and source sizes.
        sb = np.diag([320/641,180/360,1.])
        sd = np.diag([320/427,181/241,1.])
        theta = .07
        expected = np.array([[.63*np.cos(theta),-.63*np.sin(theta),180.],
                             [.63*np.sin(theta),.63*np.cos(theta),90.],[0,0,1.]])
        native = rng.uniform([0,0],[426,240],size=(90,2))
        base = native@expected[:2,:2].T+expected[:2,2]
        base[:20] = rng.uniform([0,0],[640,359],size=(20,2))
        pb = (base*np.diag(sb)[:2]).astype(np.float32)
        pd = (native*np.diag(sd)[:2]).astype(np.float32)
        aligner = v.PairAligner(model='similarity')
        actual,_,stats = aligner.fit(pb,pd,sb,sd,base_hw,detail_hw)
        np.testing.assert_allclose(actual,expected,atol=1e-4)
        np.testing.assert_allclose(actual[:2,:2].T@actual[:2,:2],np.eye(2)*.63**2,atol=1e-6)
        self.assertEqual(stats['model'],'similarity')
        self.assertEqual(stats['inliers'],70)

    def test_alignment_hold_is_bounded_and_never_invents_initial_mapping(self):
        aligner = v.PairAligner(max_hold=2,max_side=64)
        images = np.zeros((32,40,3),np.uint8)
        with patch.object(aligner,'estimate',side_effect=ValueError('no texture')):
            h,stats = aligner.update(images,images,0)
            self.assertIsNone(h)
        aligner.h = np.eye(3)
        aligner.age = 0
        with patch.object(aligner,'estimate',side_effect=ValueError('no texture')):
            for i in [1,2]:
                h,stats = aligner.update(images,images,i)
                self.assertIsNotNone(h)
                self.assertEqual(stats['method'],'held')
            h,stats = aligner.update(images,images,3)
            self.assertIsNone(h)
            self.assertEqual(stats['method'],'unavailable')

    def test_video_reader_phase_is_forward_and_can_restart_next_cycle(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'test.mp4'
            write_video(path,[np.full((32,40,3),i*50,np.uint8) for i in range(5)])
            reader = v.VideoReader(path)
            try:
                for phase,index in [(0,0),(.25,1),(.5,2),(1,4),(0,0)]:
                    image = reader.at_phase(phase)
                    self.assertEqual(reader.index,index)
                    self.assertLess(abs(float(image.mean())-index*50),5)
            finally:
                reader.close()

    def test_zoom_coverage_gate_stages_and_geometric_overlap(self):
        hw = (120,160)
        hs = [np.eye(3),hzoom(hw,2),hzoom(hw,4)]
        qs = [v.project_quad(h,hw) for h in hs]
        gates = []
        for progress in np.linspace(0,1,101):
            opacity,coverage = v.zoom_layer_opacities(hs,[hw]*3,v.zoom_quad(qs,progress),progress)
            gates.append(opacity)
            self.assertTrue(all(0 <= x <= 1 for x in coverage))
        gates = np.asarray(gates)
        np.testing.assert_allclose(gates[0],[1,0,0])
        np.testing.assert_allclose(gates[50],[1,1,0])
        np.testing.assert_allclose(gates[-1],[1,1,1])
        self.assertTrue((np.diff(gates,axis=0) >= -1e-6).all())
        self.assertTrue(((gates[:,1]>0)&(gates[:,1]<1)).any())
        self.assertTrue(((gates[:,2]>0)&(gates[:,2]<1)).any())
        shifted = hs[2].copy();shifted[0,2] += 1000
        opacity,coverage = v.zoom_layer_opacities([hs[0],hs[1],shifted],[hw]*3,qs[2],1.)
        self.assertEqual(opacity[2],0.)
        self.assertEqual(coverage[2],0.)

    def test_two_real_output_segments_reverse_zoom_but_not_video_playback(self):
        hw = (32,40)
        count = 5
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            for channel,name in enumerate(v.NAMES):
                frames = []
                for i in range(count):
                    frame = np.zeros((*hw,3),np.uint8)
                    frame[:,:,channel] = 100+round(80*np.sin(np.pi*i/(count-1)))
                    frames.append(frame)
                write_video(case/f'{name}.mp4',frames)
            with patch.object(v.PairAligner,'update',return_value=(hzoom(hw,2),dict(method='test',inliers=100))):
                report = v.run_spiral_case(case,dict(frames_per_segment=count,zoom_alpha_max_step=1.))
            self.assertEqual(report['status'],'ok')
            self.assertEqual(report['frames_per_segment'],count)
            output = case/'spiral_blending'
            timeline = json.loads((output/'timeline.json').read_text())
            for segment in [0,1]:
                rows = timeline[segment*count:(segment+1)*count]
                self.assertEqual([row['source_frames'][0] for row in rows],list(range(count)))
                self.assertEqual([row['phase'] for row in rows],np.linspace(0,1,count).tolist())
            self.assertEqual(timeline[0]['zoom_progress'],0.)
            self.assertEqual(timeline[count-1]['zoom_progress'],1.)
            self.assertEqual(timeline[count]['zoom_progress'],1.)
            self.assertEqual(timeline[-1]['zoom_progress'],0.)
            np.testing.assert_allclose(timeline[0]['layer_opacities'],[1,0,0])
            np.testing.assert_allclose(timeline[count//2]['layer_opacities'],[1,1,0])
            np.testing.assert_allclose(timeline[count-1]['layer_opacities'],[1,1,1])
            np.testing.assert_allclose(timeline[count]['layer_opacities'],[1,1,1])
            np.testing.assert_allclose(timeline[-1]['layer_opacities'],[1,0,0])
            self.assertTrue((np.diff([row['unwrapped_phase'] for row in timeline]) >= 0).all())
            for name,expected_count in [('spiral_long_to_close.mp4',count),('spiral_close_to_long.mp4',count),('spiral_roundtrip.mp4',count*2)]:
                self.assertEqual(len(read_video(output/name)),expected_count)
            self.assertTrue((output/'preview/in_000004_weights.png').is_file())
            self.assertTrue((output/'preview/out_000000.png').is_file())

    def test_fixed_long_view_replaces_details_without_zoom_and_trims_later_borders(self):
        hw = (64,80)
        count = 9
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            for channel,name in enumerate(v.NAMES):
                frame = np.zeros((*hw,3),np.uint8)
                frame[:,:,channel] = 220
                if name == 'close':
                    # Magenta generated border must not enter later composites.
                    frame[:8] = (220,0,220)
                write_video(case/f'{name}.mp4',[frame]*count)
            with patch.object(v.PairAligner,'update',return_value=(hzoom(hw,2),dict(method='test'))):
                report = v.run_spiral_case(case,dict(enable_zoom=False,detail_border_trim=.15,
                    local_alignment=False,frames_per_segment=count))
            self.assertEqual(report['total_frames'],count)
            self.assertEqual(report['render_hw'],list(hw))
            output = case/'spiral_blending'
            frames = read_video(output/'long_replaced.mp4')
            self.assertEqual(len(frames),count)
            for frame in frames:
                self.assertGreater(int(frame[32,40,2]),200)  # close center
                self.assertGreater(int(frame[2,2,0]),200)  # long background
            timeline = json.loads((output/'timeline.json').read_text())
            self.assertEqual([r['source_frames'][0] for r in timeline],list(range(count)))
            trims = [r['detail_border_trim'] for r in timeline]
            self.assertEqual(trims[0],0.)
            self.assertEqual(trims[-1],.15)
            self.assertTrue(np.all(np.diff(trims)>0))
            self.assertLess(trims[1],.02)
            self.assertAlmostEqual(trims[4],.075)
            matches = [json.loads(line) for line in (output/'match_frames.jsonl').read_text().splitlines()]
            self.assertEqual(len(matches),count)
            self.assertEqual([row['frame'] for row in matches],list(range(count)))
            self.assertEqual([row['detail_border_trim'] for row in matches],trims)
            self.assertEqual(matches[1]['close']['route'],'via_mid')
            self.assertEqual(matches[1]['mid']['pair']['method'],'test')
            self.assertLess(matches[1]['close']['stabilized']['max_corner_step_long_px'],1e-4)
            self.assertIsNone(matches[0]['mid']['raw']['max_corner_step_long_px'])
            self.assertEqual(len(matches[0]['close']['stabilized']['bbox_long_px']),4)

            for row in timeline:
                self.assertEqual(row['zoom_progress'],0.)
                np.testing.assert_array_equal(row['target_quad_in_long'],v.corners(hw))
            self.assertFalse((output/'spiral_roundtrip.mp4').exists())
            self.assertTrue((output/'preview/long_000008_compare.png').is_file())

    def test_trim_excludes_blurry_band_and_feathers_inside_valid_detail(self):
        hw = (100,160)
        blender = v.FrameBlender([hw]*3,border_trim=.1)
        np.testing.assert_array_equal(blender.masks[0],1.)
        for mask in blender.masks[1:]:
            self.assertTrue((mask[:11] == 0).all())
            self.assertTrue((mask[:,:17] == 0).all())
            self.assertGreater(mask[50,80],.99)
            self.assertGreater(mask[14,80],0.)
            self.assertLess(mask[14,80],1.)
        with self.assertRaises(ValueError):
            v.FrameBlender([hw]*3,border_trim=.5)

    def test_full_video_pipeline_with_actual_feature_alignment(self):
        hw = (192,256)
        rng = np.random.default_rng(20)
        base = cv2.GaussianBlur(rng.integers(0,256,(*hw,3),dtype=np.uint8),(3,3),.5)
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            for factor,name in zip([1,2,4],v.NAMES):
                frames = []
                for dx in [0,1,0]:
                    moved = cv2.warpAffine(base,np.array([[1.,0,dx],[0,1.,0]]),(hw[1],hw[0]))
                    frames.append(cv2.warpPerspective(moved,np.linalg.inv(hzoom(hw,factor)),(hw[1],hw[0])))
                write_video(case/f'{name}.mp4',frames)
            report = v.run_spiral_case(case,dict(frames_per_segment=3,match_max_side=256))
            self.assertEqual(report['status'],'ok')
            self.assertEqual(report['unavailable_close_phases'],0)
            self.assertEqual(len(read_video(case/'spiral_blending/spiral_roundtrip.mp4')),6)

    def test_unalignable_case_has_failed_report_and_releases_video_handles(self):
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            for name in v.NAMES:
                write_video(case/f'{name}.mp4',[np.zeros((32,40,3),np.uint8)]*3)
            with patch.object(v.PairAligner,'update',return_value=(None,dict(method='unavailable'))):
                with self.assertRaisesRegex(ValueError,'Cannot align close'):
                    v.run_spiral_case(case)
            report = json.loads((case/'spiral_blending/run_report.json').read_text())
            self.assertEqual(report['status'],'failed')
