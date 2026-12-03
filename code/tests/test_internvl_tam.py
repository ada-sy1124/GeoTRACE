from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'GeoTC'),str(ROOT/'GeoRound'),str(ROOT)]
from tam_model import hidden_states, sequence_layout, map_to_source
from internvl_maps import project_source


def fixture(version='v2'):
    ids=[1,2]+[4]*12+[5,8,9,17,18,19]
    return NS(inputs={'input_ids':torch.tensor([ids])}, image_token_id=4,
        eos_ids=[17], num_tiles=3, rows=1, columns=2, thumbnail=True,
        multimodal_model=NS(num_image_token=4,config=NS(ps_version=version)),
        processor=NS(tokenizer=NS()), original=torch.zeros(1,3,4,8))


def test_tile_positions_are_stitched_not_stretched():
    native=fixture()
    space=NS(native=native,args=NS(model='internvl35'),image=Image.new('RGB',(4,2)),x=torch.zeros(1))
    prompt,visual,shapes,start,end=sequence_layout(space,[22,23],len(native.inputs['input_ids'][0])+1)
    assert visual==list(range(2,14))
    assert shapes==[(2,2)]*3
    assert (start,end)==(14,17)
    pieces=[np.zeros((2,2)),np.full((2,2),255.),np.full((2,2),102.)]
    result=map_to_source(pieces,space)
    torch.testing.assert_close(result[0,0],torch.tensor([[.2,.2,.7,.7],[.2,.2,.7,.7]]))


def test_pixel_shuffle_v1_axes_and_no_thumbnail():
    native=fixture('v1');native.rows=native.columns=1;native.thumbnail=False
    values=np.array([[0,1],[2,3]],dtype=np.float32)
    result=project_source(native,[values],Image.new('RGB',(2,2)),'cpu')
    torch.testing.assert_close(result[0,0],torch.tensor(values.T.copy()))


def test_hidden_capture_uses_embeds_only_and_releases_hook():
    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__();self.head=torch.nn.Linear(3,30)
        def get_output_embeddings(self): return self.head
        def forward(self,inputs_embeds,attention_mask,**kw):
            assert 'input_ids' not in kw
            return self.head(inputs_embeds.cumsum(1))
    native=fixture();native.model=LM();values=torch.randn(1,21,3)
    native.inputs_for=lambda image,prefix:dict(input_ids=torch.zeros(1,21,dtype=torch.long),
        inputs_embeds=values,attention_mask=torch.ones(1,21))
    hidden,head=hidden_states(native,[22,23],'internvl35')
    torch.testing.assert_close(hidden,values[0].cumsum(0))
    assert not head._forward_pre_hooks
