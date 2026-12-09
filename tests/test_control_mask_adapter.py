"""CPU contract checks; no diffusion weights, GPU, or DA3 installation required."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file

path = Path(__file__).resolve().parents[1] / 'VideoX-Fun/videox_fun/models/control_mask_adapter.py'
spec = importlib.util.spec_from_file_location('control_mask_adapter', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.out_dim = 48
        self.patch_embedding = torch.nn.Conv3d(148, 4, 1)
        self.projection = torch.nn.Linear(3, 2, bias=False)

    def forward(self, *, x, y):
        return y


class MaskContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_temporal_groups_first_frame_and_mask_polarity(self):
        mask = torch.tensor([0, 255, 0, 255, 0, 255, 255, 0, 0], dtype=torch.uint8)
        mask = mask.reshape(1, 1, 9, 1, 1).expand(1, 1, 9, 4, 4)
        latent = torch.zeros(1, 48, 3, 2, 2)
        packed = module.pack_control_mask(mask, latent)
        expected = torch.tensor([[0., 1., 1.], [0., 0., 1.], [0., 1., 0.], [0., 0., 0.]])
        torch.testing.assert_close(packed[0, :, :, 0, 0], expected)
        self.assertEqual(packed.shape, (1, 4, 3, 2, 2))
        doubled = module.pack_control_mask(mask, latent.repeat(2, 1, 1, 1, 1))
        torch.testing.assert_close(doubled[0], doubled[1])
        for value in (0, 255):
            torch.testing.assert_close(module.pack_control_mask(torch.full_like(mask, value), latent),
                                       torch.full_like(packed, value / 255.))

    def test_first_last_latents_survive_without_extra_mask_channels(self):
        model = Backbone()
        module.install_control_mask_adapter(model)
        self.assertFalse(any(p.requires_grad for p in model.control_mask_adapter.parameters()))
        model._control_mask_video = torch.ones(1, 1, 9, 4, 4)
        y = torch.randn(1, 100, 3, 2, 2)
        y[:, 48:52] = 0  # GT availability intentionally differs from coverage.
        packed = module.pack_control_mask(model._control_mask_video, y[:, :48])
        expected = model.control_mask_adapter(torch.cat([y[:, :48], packed], dim=1))
        out = model(x=torch.zeros(1, 48, 3, 2, 2), y=y)
        self.assertEqual(out.shape[1] + 48, 148)
        torch.testing.assert_close(out[:, :48], expected)
        torch.testing.assert_close(out[:, 48:52], y[:, 48:52])
        torch.testing.assert_close(out[:, 52:], y[:, 52:])
        # The same context is reused within a clip, never a full-image GPU mask.
        cache = model._control_mask_cache
        model(x=torch.zeros(1, 48, 3, 2, 2), y=y)
        self.assertIs(cache, model._control_mask_cache)

    def test_combined_checkpoint_strict_cnn_and_peft_alpha(self):
        model = Backbone()
        module.install_control_mask_adapter(model)
        cnn = module.ControlMaskAdapter()
        # The actual training launcher uses rank64, alpha32.
        down, up = torch.randn(64, 3), torch.randn(2, 64)
        state = {'control_mask_adapter.' + k: v for k, v in cnn.state_dict().items()}
        state.update({'projection.lora_A.weight': down, 'projection.lora_B.weight': up})
        before = model.projection.weight.detach().clone()
        pipe = SimpleNamespace(transformer=model)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / 'combined.safetensors')
            save_file(state, checkpoint)
            module.load_control_mask_checkpoint(pipe, checkpoint, multiplier=0.55, lora_alpha=32)
            torch.testing.assert_close(model.projection.weight, before + 0.55 * 0.5 * (up @ down))
            for key, value in cnn.state_dict().items():
                torch.testing.assert_close(model.control_mask_adapter.state_dict()[key], value)
            # Explicit alpha in a checkpoint takes precedence over the fallback.
            state['projection.alpha'] = torch.tensor(16.)
            save_file(state, checkpoint)
            before = model.projection.weight.detach().clone()
            module.load_control_mask_checkpoint(pipe, checkpoint)
            torch.testing.assert_close(model.projection.weight, before + 0.25 * (up @ down))
            del state['control_mask_adapter.conv5.bias']
            save_file(state, checkpoint)
            with self.assertRaises(RuntimeError):
                module.load_control_mask_checkpoint(pipe, checkpoint)

    def test_native_cnn_is_not_applied_twice(self):
        class Native(Backbone):
            def __init__(self):
                super().__init__()
                self.control_mask_adapter = module.ControlMaskAdapter()
            def forward(self, *, x, y):
                # Match corrected upstream: coverage is consumed before embedding.
                assert y.shape[1] == 104
                encoded = self.control_mask_adapter(y[:, :52])
                return torch.cat([encoded, y[:, 52:]], dim=1)
        model = Native()
        module.install_control_mask_adapter(model)
        model._control_mask_video = torch.ones(1, 1, 5, 4, 4)
        y = torch.randn(1, 100, 2, 2, 2)
        packed = module.pack_control_mask(model._control_mask_video, y[:, :48])
        expected = model.control_mask_adapter(torch.cat([y[:, :48], packed], dim=1))
        out = model(x=torch.zeros(1, 48, 2, 2, 2), y=y)
        torch.testing.assert_close(out[:, :48], expected)
        self.assertEqual(out.shape[1], 100)
        torch.testing.assert_close(out[:, 48:], y[:, 48:])

    def test_coverage_and_gt_availability_are_independent(self):
        model = Backbone()
        module.install_control_mask_adapter(model)
        latent = torch.zeros(1, 48, 3, 2, 2)
        y = torch.randn(1, 100, 3, 2, 2)
        y[:, 48:52] = torch.arange(4.).reshape(1, 4, 1, 1, 1) / 3
        model._control_mask_video = torch.zeros(1, 1, 9, 4, 4)
        unknown = model(x=latent, y=y)
        model._control_mask_video = torch.ones(1, 1, 9, 4, 4)
        model._control_mask_cache = None
        known = model(x=latent, y=y)
        # Different geometry coverage changes CNN features, never the GT mask.
        self.assertFalse(torch.allclose(known[:, :48], unknown[:, :48]))
        torch.testing.assert_close(known[:, 48:], y[:, 48:])
        torch.testing.assert_close(unknown[:, 48:], y[:, 48:])
        other_gt = y.clone()
        other_gt[:, 48:52] = 1 - other_gt[:, 48:52]
        changed_gt = model(x=latent, y=other_gt)
        torch.testing.assert_close(changed_gt[:, :48], known[:, :48])
        torch.testing.assert_close(changed_gt[:, 48:], other_gt[:, 48:])

    def test_bad_conditions_fail_early(self):
        latent = torch.zeros(1, 48, 3, 2, 2)
        for mask in (torch.ones(1, 1, 8, 4, 4), torch.ones(1, 3, 9, 4, 4),
                     torch.ones(1, 1, 5, 4, 4), torch.full((1, 1, 9, 4, 4), float('nan'))):
            with self.assertRaises(ValueError): module.pack_control_mask(mask, latent)
        model = Backbone()
        module.install_control_mask_adapter(model)
        with self.assertRaises(ValueError): model(x=latent, y=torch.ones(1, 100, 3, 2, 2))
        model._control_mask_video = torch.ones(1, 1, 9, 4, 4)
        with self.assertRaises(ValueError): model(x=latent, y=torch.ones(1, 104, 3, 2, 2))


if __name__ == '__main__':
    unittest.main()
