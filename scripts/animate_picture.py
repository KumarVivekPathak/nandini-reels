#!/usr/bin/env python3
"""Make a drawn picture move, with FastWan2.2 TI2V 5B (Apache 2.0) on the CPU, 10 to 20 minutes a clip.

    python scripts/animate_picture.py jobs.json

jobs: [{"name": "scene2", "image": "assets/cartoon/scene2.png", "w": 704, "h": 1280, "frames": 49,
        "init": 1, "sig": [0.97, 0.8, 0.5], "keep": 1.0, "prompt": "what moves"}]
frames: 4 x n + 1, at 24 a second. keep: how firmly light and colour stay those of the drawing.
Models in .cache/models: wan (Wan-AI/Wan2.2-TI2V-5B-Diffusers without its transformer weights),
fw (Kijai/WanVideo_comfy FastWan/Wan2_2-TI2V-5B-FastWanFullAttn_bf16.safetensors),
tae (lightx2v/Autoencoders lighttaew2_2_v2.safetensors and taew2_2.safetensors). Clips go to .cache/anim/<name>.mp4.
"""
import json,sys,os,time,gc,hashlib,torch,numpy as np
from PIL import Image
os.makedirs(".cache/anim/emb",exist_ok=True); W=".cache/models/wan"; F=".cache/models/fw/FastWan/Wan2_2-TI2V-5B-FastWanFullAttn_bf16.safetensors"
torch.set_num_threads(4); torch.set_grad_enabled(False)
jobs=json.load(open(sys.argv[1])); bf=torch.bfloat16
key=lambda p:".cache/anim/emb/"+hashlib.md5(p.encode()).hexdigest()+".pt"
log=lambda *a:print(*a,round(time.time()-T0),"s",flush=True); T0=time.time()
todo=[j for j in jobs if not os.path.exists(key(j["prompt"]))]
if todo:
    from transformers import UMT5EncoderModel,AutoTokenizer
    tk=AutoTokenizer.from_pretrained(W+"/tokenizer"); te=UMT5EncoderModel.from_pretrained(W+"/text_encoder",dtype=bf)
    for j in todo:
        i=tk(j["prompt"],return_tensors="pt",padding="max_length",max_length=512,truncation=True)
        e=te(i.input_ids,i.attention_mask).last_hidden_state; e[:,int(i.attention_mask.sum()):]=0
        torch.save(e.clone(),key(j["prompt"]))
    del te;gc.collect();log("text")
from diffusers import AutoencoderKLWan,WanTransformer3DModel
def vae(): return AutoencoderKLWan.from_pretrained(W+"/vae",torch_dtype=torch.float32)
new=[j for j in jobs if not os.path.exists(f".cache/anim/{j['name']}.pt")]
v=vae(); mean=torch.tensor(v.config.latents_mean).view(1,-1,1,1,1); std=torch.tensor(v.config.latents_std).view(1,-1,1,1,1)
for j in new:
    im=Image.open(j["image"]).convert("RGB").resize((j["w"],j["h"]),Image.LANCZOS)
    x=torch.from_numpy(np.array(im)).permute(2,0,1)[None,:,None].float()/127.5-1
    j["z"]=(v.encode(x).latent_dist.mode()-mean)/std
    if j.get("hold"):   # how this picture looks as a video that stands still
        q=(v.encode(x.repeat(1,1,9,1,1)).latent_dist.mode()-mean)/std
        n=(j["frames"]-1)//4+1; j["still"]=torch.cat([q,q[:,:,-1:].repeat(1,1,max(0,n-q.shape[2]),1,1)],2)[:,:,:n]
del v;gc.collect();log("encoded")
m=None if not new else WanTransformer3DModel.from_single_file(F,config=W,subfolder="transformer",torch_dtype=bf);log("model")
for j in new:
    z=j["z"]; f=(j["frames"]-1)//4+1; g=torch.Generator().manual_seed(j.get("seed",1))
    shape=(1,48,f,z.shape[3],z.shape[4]); mask=torch.ones(1,1,f,z.shape[3],z.shape[4]); mask[:,:,0]=0
    e=torch.load(key(j["prompt"])); x0=None
    for s in j.get("sig",[1.0,.757,.522]):
        n=torch.randn(shape,generator=g); x0=j.get('still',z.expand(-1,-1,f,-1,-1)) if (x0 is None and j.get('init')) else x0; x=n if x0 is None else (1-s)*x0+s*n
        x=x*mask+z*(1-mask); ts=(mask[0,0,:,::2,::2]*s*1000).flatten()[None]
        o=m(hidden_states=x.to(bf),timestep=ts,encoder_hidden_states=e,return_dict=False)[0].float()
        x0=x-s*o
        if j.get('keep'):   # hold brightness, contrast and colour at those of the drawing
            r=x0[:,:,1:]; d=(2,3,4); zz=z[:,:,:1]
            r2=(r-r.mean(d,True))/(r.std(d,keepdim=True)+1e-5)*zz.std(d,keepdim=True)+zz.mean(d,True)
            x0=torch.cat([x0[:,:,:1],r*(1-j['keep'])+r2*j['keep']],2)
        x0=x0*mask+z*(1-mask); log(j["name"],s)
    torch.save(x0,f".cache/anim/{j['name']}.pt")
del m;gc.collect()

# turn the results into video
import torch.nn as nn,torch.nn.functional as Fn,subprocess
from safetensors.torch import load_file
def C(a,b,**k): return nn.Conv2d(a,b,3,padding=1,**k)
class Clamp(nn.Module):
    def forward(s,x): return torch.tanh(x/3)*3
class Mem(nn.Module):
    def __init__(s,n): super().__init__(); s.conv=nn.Sequential(C(2*n,n),nn.ReLU(),C(n,n),nn.ReLU(),C(n,n))
    def forward(s,x): return Fn.relu(s.conv(torch.cat([x,torch.cat([torch.zeros_like(x[:1]),x[:-1]])],1))+x)
class Grow(nn.Module):
    def __init__(s,n,k): super().__init__(); s.conv=nn.Conv2d(n,n*k,1,bias=False)
    def forward(s,x): b,c,h,w=x.shape; return s.conv(x).reshape(-1,c,h,w)
class Tae(nn.Module):
    def __init__(s,f):
        super().__init__(); U=lambda: nn.Upsample(scale_factor=2)
        s.decoder=nn.Sequential(Clamp(),C(48,256),nn.ReLU(),Mem(256),Mem(256),Mem(256),U(),Grow(256,1),C(256,128,bias=False),Mem(128),Mem(128),Mem(128),U(),Grow(128,2),C(128,64,bias=False),Mem(64),Mem(64),Mem(64),U(),Grow(64,2),C(64,64,bias=False),nn.ReLU(),C(64,12))
        d={k:v.float() for k,v in load_file(f).items() if k.startswith("decoder")}; s.load_state_dict(d)
    def forward(s,z):  # 1,48,f,h,w -> T,3,H,W in 0..1
        return Fn.pixel_shuffle(s.decoder(z[0].transpose(0,1)),2).clamp(0,1)[3:]
_c=json.load(open(".cache/models/wan/vae/config.json"))
mean=torch.tensor(_c["latents_mean"]).view(1,-1,1,1,1); std=torch.tensor(_c["latents_std"]).view(1,-1,1,1,1)
A=Tae(".cache/models/tae/lighttaew2_2_v2.safetensors"); B=Tae(".cache/models/tae/taew2_2.safetensors")
m=lambda z:(A(z*std+mean)+B(z))/2   # two small decoders averaged: less canvas pattern
for n in [j["name"] for j in jobs]:
    z=torch.load(f".cache/anim/{n}.pt"); T=z.shape[2]
    # overlap chunks so long clips stay within memory
    out=[];i=0
    while i<T:
        a=max(0,i-4); y=m(z[:,:,a:i+6]); out.append(y[(0 if i==0 else (i-a)*4-3):]); i+=6
    y=(torch.cat(out).permute(0,2,3,1)*255).round().byte().numpy(); print(n,y.shape,flush=True)
    p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{y.shape[2]}x{y.shape[1]}","-r","24","-i","-","-c:v","libx264","-crf","8","-pix_fmt","yuv420p",f".cache/anim/{n}.mp4"],stdin=subprocess.PIPE)
    p.stdin.write(y.tobytes());p.stdin.close();p.wait()
