import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'DA3/src'))
a = importlib.import_module('depth_anything_3.utils.video_spatial_alignment')
v = importlib.import_module('depth_anything_3.utils.video_spiral_blend')


class VideoSpatialAlignmentTest(unittest.TestCase):
    def texture(self,hw=(128,160)):
        rng = np.random.default_rng(43)
        gray = cv2.GaussianBlur(rng.integers(0,256,hw,dtype=np.uint8),(3,3),.8)
        return np.repeat(gray[:,:,None],3,axis=2)

    def test_dense_residual_corrects_translation_in_the_right_direction(self):
        base = self.texture()
        detail = cv2.warpAffine(base,np.array([[1.,0,5.],[0,1.,-3.]]),(160,128))
        correction,stats,diagnostic = a.LocalRefiner(max_side=160).compute(base,detail,np.eye(3))
        core = np.s_[20:-20,20:-20]
        median = np.median(correction['flow'][core],axis=(0,1))
        np.testing.assert_allclose(median,[5.,-3.],atol=.7)
        before = abs(base[core].astype(float)-detail[core]).mean()
        after = abs(base[core].astype(float)-diagnostic['corrected'][core]).mean()
        self.assertLess(after,before*.35)
        self.assertGreater(stats['reliable_fraction'],.5)
        mx,my,reliability = a.residual_remap(np.eye(3),correction,(128,160))
        np.testing.assert_allclose([mx[64,80]-80,my[64,80]-64],[5.,-3.],atol=.7)
        self.assertGreater(reliability[64,80],.5)

    def test_local_flow_corrects_nonrigid_row_wobble(self):
        base = self.texture()
        y,x = np.indices(base.shape[:2],dtype=np.float32)
        dx = 5*np.sin(y/18)
        detail = cv2.remap(base,x-dx,y,cv2.INTER_LINEAR)
        correction,stats,diagnostic = a.LocalRefiner(max_side=160).compute(base,detail,np.eye(3))
        core = np.s_[20:-20,20:-20]
        before = abs(base[core].astype(float)-detail[core]).mean()
        after = abs(base[core].astype(float)-diagnostic['corrected'][core]).mean()
        self.assertLess(after,before*.5)
        self.assertGreater(stats['reliable_fraction'],.4)

    def test_excessive_flow_is_rejected_not_used_as_a_large_pixel_jump(self):
        base = self.texture((32,40))
        huge = np.full((32,40,2),100.,np.float32)
        refiner = a.LocalRefiner(max_side=40,max_shift=24)
        with patch.object(refiner,'flow',side_effect=[huge,-huge]):
            correction,stats,_ = refiner.compute(base,base,np.eye(3))
        self.assertEqual(stats['reliable_fraction'],0.)
        self.assertFalse(correction['confidence'].any())
        self.assertFalse(correction['flow'].any())

    def test_reliability_weights_do_not_brighten_or_darken_premultiplied_blend(self):
        hw = (64,80)
        image = np.full((*hw,3),100,np.uint8)
        hs = [np.eye(3),np.array([[.5,0,20],[0,.5,16],[0,0,1.]]),
              np.array([[.25,0,30],[0,.25,24],[0,0,1.]])]
        correction = dict(flow=np.zeros((*hw,2),np.float32),confidence=np.full(hw,.2,np.float32),scale=np.eye(3))
        rgb,weights,coverage = v.FrameBlender([hw]*3).render([image]*3,hs,v.corners(hw),hw,[None,correction,correction])
        np.testing.assert_allclose(rgb,100,atol=1)
        np.testing.assert_allclose(weights.sum(2),1.,atol=1e-6)
        self.assertEqual(coverage,1.)

    def test_zero_flow_confidence_returns_global_detail_coordinates(self):
        hw = (32,40)
        correction = dict(flow=np.full((*hw,2),7.,np.float32),
                          confidence=np.zeros(hw,np.float32),scale=np.eye(3))
        mx,my,valid = a.residual_remap(np.eye(3),correction,hw)
        y,x = np.indices(hw)
        np.testing.assert_allclose(mx,x)
        np.testing.assert_allclose(my,y)
        self.assertTrue(valid.all())

    def test_close_opacity_survives_low_confidence_and_keeps_original_feather(self):
        hw = (64,80)
        images = [np.full((*hw,3),color,np.uint8) for color in
                  [[255,0,0],[0,255,0],[0,0,255]]]
        hs = [np.eye(3),np.array([[.5,0,20],[0,.5,16],[0,0,1.]]),
              np.array([[.25,0,30],[0,.25,24],[0,0,1.]])]
        quad = v.project_quad(hs[-1],hw)
        blender = v.FrameBlender([hw]*3)
        baseline,bw,_ = blender.render(images,hs,quad,hw)
        for confidence in [0.,.1,.5,1.]:
            correction = dict(flow=np.zeros((*hw,2),np.float32),
                confidence=np.full(hw,confidence,np.float32),scale=np.eye(3))
            rgb,weights,_ = blender.render(images,hs,quad,hw,[None,correction,correction])
            np.testing.assert_array_equal(rgb,baseline)
            np.testing.assert_allclose(weights,bw,atol=1e-6)
            np.testing.assert_array_equal(rgb[20:-20,20:-20],np.full((24,40,3),[0,0,255],np.uint8))
            np.testing.assert_allclose(weights[20:-20,20:-20,2],1.,atol=1e-6)
        self.assertGreater(((bw[:,:,2] > 0)&(bw[:,:,2] < 1)).sum(),0)

    def test_fresh_per_frame_matching_follows_drifting_lens_footprint(self):
        base = self.texture((192,256))
        aligner = v.PairAligner(match_interval=1,max_side=256)
        for index,offset in enumerate([0,4,-5,3,0]):
            expected = np.array([[.5,0,64+offset],[0,.5,48],[0,0,1.]])
            detail = cv2.warpPerspective(base,np.linalg.inv(expected),(256,192))
            estimated,stats = aligner.update(base,detail,index)
            self.assertIsNotNone(estimated,stats)
            self.assertEqual(stats['method'],'sift')
            np.testing.assert_allclose(v.project_quad(estimated,(192,256)),v.project_quad(expected,(192,256)),atol=2.)
            self.assertLess(stats['median_error_px'],3.)

    def test_smoothing_stabilizes_framing_without_altering_spatial_warps(self):
        original = []
        for i in range(21):
            matrices = [np.eye(3)]*3
            quads = [v.corners((64,80)),v.corners((64,80))*.5+[20+(-1)**i*4,16],
                     v.corners((64,80))*.25+[30+(-1)**i*4,24]]
            original.append((matrices,quads))
        raw = np.asarray([quads for _,quads in original]).copy()
        smooth = a.smooth_geometry(original,2.)
        before = np.diff(raw[:,2].mean(1),axis=0)
        after = np.diff(np.asarray([quads for _,quads in smooth])[:,2].mean(1),axis=0)
        self.assertLess(np.linalg.norm(after),np.linalg.norm(before)*.2)
        for old,new in zip(original,smooth):
            self.assertIs(old[0],new[0])
        np.testing.assert_array_equal([quads for _,quads in original],raw)


class TemporalAlignmentTest(unittest.TestCase):
    def geometry(self,offsets):
        result = []
        for offset in offsets:
            hs = [np.eye(3)]
            for scale,origin in [(.5,(40,30)),(.25,(60,45))]:
                hs.append(None if offset is None else np.array([[scale,0,origin[0]+offset],
                    [0,scale,origin[1]],[0,0,1.]]))
            qs = [v.corners((120,160))]
            qs.extend([v.project_quad(h,(120,160)) if h is not None else qs[0].copy() for h in hs[1:]])
            result.append((hs,qs))
        return result

    def test_jitter_reduced_first_frame_anchored_and_real_drift_preserved(self):
        offsets = np.arange(31)*.6+np.r_[0,np.tile([2.,-2.],15)]
        raw = self.geometry(offsets)
        stable,_ = a.stabilize_alignment(raw,[(120,160)]*3)
        for lens in [1,2]:
            before = np.array([q[lens].mean(0) for _,q in raw])
            after = np.array([q[lens].mean(0) for _,q in stable])
            np.testing.assert_allclose(stable[0][0][lens],raw[0][0][lens],atol=1e-6)
            self.assertLess(np.linalg.norm(np.diff(after,n=2,axis=0)),np.linalg.norm(np.diff(before,n=2,axis=0))*.25)
            self.assertGreater(after[-1,0]-after[0,0],14.)
            # Source estimates were not mutated.
            np.testing.assert_array_equal(raw[-1][0][lens][0,2],([40,60][lens-1]+offsets[-1]))

    def test_single_bad_match_interpolated_instead_of_accepted(self):
        raw = self.geometry([0,1,2,80,4,5,6])
        stable,stats = a.stabilize_alignment(raw,[(120,160)]*3,sigma=0,max_step=0)
        self.assertEqual(stats[3]['2']['status'],'outlier_interpolated')
        np.testing.assert_allclose(stable[3][0][2][0,2],63.,atol=1e-5)

    def test_short_gaps_filled_long_gaps_kept_unavailable(self):
        raw = self.geometry([0,None,2,3,None,None,None,None,8])
        stable,stats = a.stabilize_alignment(raw,[(120,160)]*3,sigma=0,max_gap=2)
        self.assertIsNotNone(stable[1][0][2])
        self.assertEqual(stats[1]['2']['status'],'missing_interpolated')
        for j in [4,5,6,7]:
            self.assertIsNone(stable[j][0][2])

    def test_corner_step_limit_and_valid_projective_warps(self):
        raw = self.geometry([0,30,60,90,120])
        stable,_ = a.stabilize_alignment(raw,[(120,160)]*3,sigma=0,max_step=.025,outlier_threshold=0)
        for lens in [1,2]:
            for previous,current in zip(stable[:-1],stable[1:]):
                before = v.project_quad(previous[0][lens],(120,160))
                after = v.project_quad(current[0][lens],(120,160))
                limit = .025*np.linalg.norm(before[2]-before[0])
                self.assertLessEqual(np.linalg.norm(after-before,axis=1).max(),limit+1e-4)
        for args in [dict(sigma=-1),dict(max_step=float('nan')),dict(max_gap=-1)]:
            with self.assertRaises(ValueError):
                a.stabilize_alignment(raw,[(120,160)]*3,**args)

    def test_local_effective_offsets_smoothed_limited_and_reset(self):
        temporal = a.TemporalResidualFilter(alpha=.5,max_step=1.)
        def correction(value,confidence=1.):
            return dict(flow=np.full((8,10,2),value,np.float32),
                        confidence=np.full((8,10),confidence,np.float32),scale=np.eye(3))
        zero = temporal.update(correction(0))
        changed = temporal.update(correction(20))
        self.assertLessEqual(np.linalg.norm(changed['flow']-zero['flow'],axis=2).max(),1.+1e-6)
        returned = temporal.update(correction(20,0.))
        self.assertLess(np.linalg.norm(returned['flow']),np.linalg.norm(changed['flow']))
        np.testing.assert_array_equal(returned['confidence'],1.)
        temporal.reset()
        np.testing.assert_array_equal(temporal.update(correction(0))['flow'],0.)
