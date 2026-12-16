"""CPU contracts for direct coverage + GT endpoint conditioning."""
import ast
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import torch
from safetensors.torch import save_file

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mask_condition', root/'VideoX-Fun/videox_fun/models/control_mask_adapter.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.out_dim=48
        self.patch_embedding=torch.nn.Conv3d(148,4,1)
        self.projection=torch.nn.Linear(3,2,bias=False)
    def forward(self,*,x,y,full_ref=None):
        self.received_ref=full_ref
        return y

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_temporal_groups_and_cfg(self):
        mask=torch.tensor([0,255,0,255,0,255,255,0,0],dtype=torch.uint8).reshape(1,1,9,1,1).expand(1,1,9,4,4)
        latent=torch.zeros(1,48,3,2,2)
        packed=module.pack_control_mask(mask,latent)
        expected=torch.tensor([[0.,1.,1.],[0.,0.,1.],[0.,1.,0.],[0.,0.,0.]])
        torch.testing.assert_close(packed[0,:,:,0,0],expected)
        doubled=module.pack_control_mask(mask,latent.repeat(2,1,1,1,1))
        torch.testing.assert_close(doubled[0],doubled[1])

    def test_direct_layout_and_no_reference_prefix(self):
        model=Backbone()
        module.install_control_mask_adapter(model)
        self.assertFalse(hasattr(model,'control_mask_adapter'))
        y=torch.randn(2,100,3,2,2)
        outputs=[]
        for value in (0,1):
            model._control_mask_video=torch.full((1,1,9,4,4),value)
            model._control_mask_cache=None
            out=model(x=torch.zeros(2,48,3,2,2),y=y,full_ref=torch.ones(2,48,2,2))
            self.assertEqual(out.shape[1]+48,148)
            torch.testing.assert_close(out[:,:48],y[:,:48])
            torch.testing.assert_close(out[:,52:],y[:,52:])
            torch.testing.assert_close(out[:,48:52],torch.full_like(out[:,48:52],value))
            self.assertIsNone(model.received_ref)
            cache=model._control_mask_cache
            model(x=torch.zeros(2,48,3,2,2),y=y)
            self.assertIs(cache,model._control_mask_cache)
            outputs.append(out)
        self.assertFalse(torch.equal(outputs[0][:,48:52],outputs[1][:,48:52]))

    def test_lora_only_alpha_and_old_checkpoint_rejection(self):
        model=Backbone()
        module.install_control_mask_adapter(model)
        down,up=torch.randn(64,3),torch.randn(2,64)
        state={'projection.lora_A.weight':down,'projection.lora_B.weight':up}
        pipe=SimpleNamespace(transformer=model)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=str(Path(directory)/'endpoints.safetensors')
            save_file(state,checkpoint)
            before=model.projection.weight.detach().clone()
            module.load_control_mask_checkpoint(pipe,checkpoint,multiplier=.55,lora_alpha=32)
            torch.testing.assert_close(model.projection.weight,before+.55*.5*(up@down))
            state['projection.alpha']=torch.tensor(16.)
            save_file(state,checkpoint)
            before=model.projection.weight.detach().clone()
            module.load_control_mask_checkpoint(pipe,checkpoint)
            torch.testing.assert_close(model.projection.weight,before+.25*(up@down))
            state['control_mask_adapter.conv5.bias']=torch.zeros(48)
            save_file(state,checkpoint)
            before=model.projection.weight.detach().clone()
            with self.assertRaisesRegex(ValueError,'CNN'):
                module.load_control_mask_checkpoint(pipe,checkpoint)
            torch.testing.assert_close(model.projection.weight,before)

    def test_bad_layout(self):
        latent=torch.zeros(1,48,3,2,2)
        for mask in (torch.ones(1,1,8,4,4),torch.ones(1,3,9,4,4),torch.ones(1,1,5,4,4),
                     torch.full((1,1,9,4,4),float('nan'))):
            with self.assertRaises(ValueError): module.pack_control_mask(mask,latent)
        model=Backbone()
        module.install_control_mask_adapter(model)
        with self.assertRaises(ValueError): model(x=latent,y=torch.ones(1,100,3,2,2))
        model._control_mask_video=torch.ones(1,1,9,4,4)
        with self.assertRaises(ValueError): model(x=latent,y=torch.ones(1,104,3,2,2))

    def test_whole_endpoint_video_vae_input(self):
        from einops import rearrange
        source=root/'VideoX-Fun/videox_fun/pipeline/pipeline_wan2_2_fun_control_mask.py'
        tree=ast.parse(source.read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_prepare_mask_and_latents')
        namespace={'torch':torch,'rearrange':rearrange,
            'resize_mask':lambda mask,latent,*_:torch.nn.functional.interpolate(
                mask,size=latent.shape[-3:],mode='trilinear',align_corners=False)}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual_pipeline_prepare','exec'),namespace)
        for frames in (1,5,61,81):
            video=torch.randn(1,3,frames,4,4)
            mask=torch.full((1,1,frames,4,4),255.)
            mask[:,:,:1]=mask[:,:,-1:]=0
            seen=[]
            def encode(values):
                seen.append(values.clone())
                return torch.zeros(1,48,(frames-1)//4+1,2,2)
            obj=SimpleNamespace(mask_processor=SimpleNamespace(preprocess=lambda values,**_:values/255.),
                                encode_videos_streaming=encode)
            namespace['_prepare_mask_and_latents'](
                obj,video,mask,frames,4,4,1,torch.float32,'cpu',None,False)
            torch.testing.assert_close(seen[0][:,:,:1],video[:,:,:1])
            torch.testing.assert_close(seen[0][:,:,-1:],video[:,:,-1:])
            self.assertEqual(torch.count_nonzero(seen[0][:,:,1:-1]),0)
            self.assertEqual(seen[0].shape[2],frames)

if __name__=='__main__':
    unittest.main()
