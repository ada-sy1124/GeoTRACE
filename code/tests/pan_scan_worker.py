"""Official Gemma3 processor and tiny model: crop mapping, TF, gradients.

CPU, transformers 4.57.1 / 5.13.0; tokenizer fixture only, no pretrained weights.
"""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import transformers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import Gemma3Processor, Gemma3Config, Gemma3ForConditionalGeneration, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoTC'), str(ROOT/'GeoRound'), str(ROOT)]
import shared
from backbones import GemmaPanScanImage, load_extended


def fixture(enabled):
    if int(transformers.__version__.split('.')[0]) >= 5:
        from transformers import Gemma3ImageProcessor as IP
    else:
        from transformers import Gemma3ImageProcessorFast as IP
    words = ['<pad>', '<bos>', '<eos>', '<image_soft_token>', '<start_of_image>', '<end_of_image>', '<unk>', 'user', 'assistant', 'question', '<end_of_turn>']
    raw = Tokenizer(WordLevel({s:i for i,s in enumerate(words)}, unk_token='<unk>'))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token='<bos>', eos_token='<eos>',
        unk_token='<unk>', pad_token='<pad>', additional_special_tokens=words[3:6])
    tokenizer.image_token = words[3]
    tokenizer.image_token_id = 3
    tokenizer.boi_token, tokenizer.eoi_token = words[4:6]
    ip = IP(size={'height':16, 'width':16}, do_pan_and_scan=enabled,
        pan_and_scan_min_crop_size=8, pan_and_scan_max_num_crops=4,
        pan_and_scan_min_ratio_to_activate=1.2)
    template = '{{ bos_token }}user <start_of_image> question <end_of_turn> assistant'
    processor = Gemma3Processor(ip, tokenizer, chat_template=template, image_seq_length=4)
    cfg = Gemma3Config(mm_tokens_per_image=4, image_token_index=3, boi_token_index=4, eoi_token_index=5,
        text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, query_pre_attn_scalar=16,
            layer_types=['sliding_attention','full_attention'], sliding_window=128,
            bos_token_id=1, eos_token_id=2, pad_token_id=0),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, image_size=16, patch_size=4))
    model = Gemma3ForConditionalGeneration(cfg).eval().requires_grad_(False)
    # HF initializes this projector to zero; real checkpoints supply learned
    # weights. Give the random test model a nonzero image-to-text connection.
    for name, parameter in model.named_parameters():
        if name.endswith('mm_input_projection_weight'):
            torch.nn.init.normal_(parameter, std=.02)
    return model, processor


class PanScanTests(unittest.TestCase):
    def test_crop_maps_return_to_their_own_source_regions(self):
        from gemma_maps import visual_layout, view_boxes, project_source
        from tam_model import map_to_source
        for size in ((48,20),(20,49)):
            model,processor=fixture(True)
            image=Image.new('RGB',size,(30,90,180))
            native=GemmaPanScanImage(model,processor,image,'question',2)
            indices,shapes=visual_layout(native)
            self.assertEqual(shapes,[(2,2)]*3)
            self.assertEqual(len(indices),12)
            boxes=view_boxes(native)
            self.assertEqual(boxes[0],(0,0,*size))
            maps=[np.full((2,2),.4),np.zeros((2,2)),np.ones((2,2))]
            result=project_source(native,maps,image,'cpu')
            x0,y0,x1,y1=boxes[1]
            torch.testing.assert_close(result[...,y0:y1,x0:x1],torch.full_like(result[...,y0:y1,x0:x1],.2))
            x0,y0,x1,y1=boxes[2]
            torch.testing.assert_close(result[...,y0:y1,x0:x1],torch.full_like(result[...,y0:y1,x0:x1],.7))
            space=NS(native=native,args=NS(model='gemma3'),image=image,x=native.original)
            torch.testing.assert_close(map_to_source([m*255 for m in maps],space),result)

    def test_three_baselines_with_native_targets(self):
        from tam_method import attribute as tam
        from llava_cam import attribute as cam, target_forward
        from attnlrp import attribute as lrp
        from tam_model import sequence_layout
        for enabled in (False,True):
            torch.manual_seed(31)
            model,processor=fixture(enabled)
            image=Image.fromarray(np.random.default_rng(4).integers(0,256,(20,48,3),dtype=np.uint8))
            native=GemmaPanScanImage(model,processor,image,'question',2)
            args=NS(model='gemma3',cam_layer=0,cam_samples=2,cam_noise_std=.1)
            space=NS(native=native,args=args,image=image,x=native.original)
            targets=[NS(tokens=[7,8,9],positions=[0,1,2])]
            length=native.prompt_length+2
            layout=sequence_layout(space,targets[0].tokens,length)
            self.assertEqual(layout[2],[(2,2)]*(3 if enabled else 1))
            with torch.no_grad():
                before=model(**native.inputs_for(space.x,targets[0].tokens[:-1]),use_cache=False).logits.detach().clone()
            for target in targets:
                dense=before[0,-3:][target.positions, [target.tokens[p] for p in target.positions]].float()
                torch.testing.assert_close(target_forward(space,space.x,target),dense.sum(),rtol=1e-5,atol=1e-5)
                for attribute in (tam,cam,lrp):
                    with tempfile.TemporaryDirectory() as folder:
                        result,info=attribute(space,target,Path(folder))
                        self.assertEqual(result.shape,(1,1,20,48))
                        self.assertTrue(torch.isfinite(result).all())
                        self.assertIsNot(info.get('valid'),False)
            with torch.no_grad():
                after=model(**native.inputs_for(space.x,targets[0].tokens[:-1]),use_cache=False).logits
            torch.testing.assert_close(after,before,rtol=0,atol=0)

    def test_load_routing_preserves_omitted_flag(self):
        import importlib.util
        paths=('GeoToken_Weight/sources/v3/raw/adapters.py',
               'GeoToken_Weight/sources/raw/adapters.py','GeoTC/raw/adapters.py')
        for index,path in enumerate(paths):
            spec=importlib.util.spec_from_file_location(f'pas_route_{index}',ROOT/path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            for enabled in (0,1):
                sentinel=object()
                with patch('backbones.load_extended',return_value=sentinel) as load:
                    self.assertIs(module.load(NS(model='gemma3',gemma_pan_and_scan=enabled)),sentinel)
                    load.assert_called_once()
            with patch.object(module,'load_model',return_value=('model','processor')) as load:
                result=module.load(NS(model='gemma3'))
                self.assertIs(result[2],module.GemmaImage)
                load.assert_called_once()

    def test_native_processor_crops_tf_and_gradient(self):
        torch.manual_seed(7)
        image = Image.fromarray(np.random.default_rng(4).integers(0,256,(20,48,3),dtype=np.uint8))
        canvases = []
        for enabled in (False, True):
            model, processor = fixture(enabled)
            native = GemmaPanScanImage(model, processor, image, 'question', 2)
            canvases.append(native.original)
            self.assertEqual(native.image_layout['image_views'], 3 if enabled else 1)
            rebuilt = native.inputs_for(native.original)
            torch.testing.assert_close(rebuilt['pixel_values'], native.inputs['pixel_values'])
            self.assertEqual(int((rebuilt['input_ids']==3).sum()), (3 if enabled else 1)*4)
            self.assertTrue((rebuilt['token_type_ids'][rebuilt['input_ids']==3] == 1).all())
            x = native.original.detach().clone().requires_grad_(True)
            tokens = [7,8,9]
            logits = native.teacher_logits(x, tokens)
            full = model(**native.inputs_for(native.original, tokens), use_cache=False).logits[0]
            torch.testing.assert_close(logits, full[native.prompt_length-1:native.prompt_length+2],
                                       rtol=1e-4, atol=1e-5)
            grad, = torch.autograd.grad(logits.log_softmax(-1)[range(3),tokens].sum(), x)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0.)
            # Left-half source intervention must change global + left crop, not the right crop.
            if enabled:
                altered = native.original.clone(); altered[:,:,:,:24] = 0
                changes = (native.inputs_for(altered)['pixel_values']-rebuilt['pixel_values']).abs().flatten(1).sum(1)
                self.assertGreater(float(changes[0]), 0.)
                self.assertGreater(float(changes[1]), 0.)
                self.assertEqual(float(changes[2]), 0.)
            answer, _ = native.generate(native.original)
            self.assertLessEqual(len(answer['token_ids']), 2)
        torch.testing.assert_close(*canvases)

    def test_nearly_square_native_threshold_and_explicit_override(self):
        model, processor = fixture(True)
        image = Image.new('RGB', (64,61), (30,90,180))
        self.assertEqual(GemmaPanScanImage(model,processor,image,'question',2).image_layout['local_crops'],0)
        processor.image_processor.pan_and_scan_min_ratio_to_activate = 1.
        self.assertEqual(GemmaPanScanImage(model,processor,image,'question',2).image_layout['local_crops'],2)

    def test_loader_options_and_real_checkpoint_reload(self):
        model, processor = fixture(False)
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            args = NS(model='gemma3', model_path=path, dtype='float32', device_map=None,
                attn_implementation='sdpa', gemma_pan_and_scan=1,
                pan_and_scan_min_crop_size=8, pan_and_scan_max_num_crops=3,
                pan_and_scan_min_ratio_to_activate=1.)
            with patch('transformers.AutoProcessor.from_pretrained', return_value=processor) as loader:
                m,p,a = load_extended(args)
            self.assertTrue(loader.call_args.kwargs['use_fast'])
            n = a(m,p,Image.new('RGB',(64,61),(30,90,180)),'question',2)
            self.assertEqual(n.image_layout['local_crops'],2)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
