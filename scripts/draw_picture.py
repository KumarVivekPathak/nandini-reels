#!/usr/bin/env python3
"""Draw cartoon pictures with FLUX.2 klein 4B (Apache 2.0) on the CPU, about 5 minutes each.

    python scripts/draw_picture.py jobs.json

jobs: [{"name": "scene2", "prompt": "...", "refs": ["references/cartoon-vivan-nandini.png"], "w": 704, "h": 1280, "seeds": [1]}]
Crop each face out of the reference picture first, and call them "image 1" and "image 2" in the prompt.
Models: black-forest-labs/FLUX.2-klein-4B in .cache/models/klein. Pictures go to .cache/draw/.
"""
import json,sys,os,time,gc,hashlib,torch
from PIL import Image
os.makedirs(".cache/draw/emb",exist_ok=True); M=".cache/models/klein"
from diffusers import Flux2KleinPipeline
jobs=json.load(open(sys.argv[1]))
key=lambda p:".cache/draw/emb/"+hashlib.md5(p.encode()).hexdigest()+".pt"
todo=[j for j in jobs if not os.path.exists(key(j["prompt"]))]
torch.set_num_threads(4)
if todo:
    p=Flux2KleinPipeline.from_pretrained(M,transformer=None,vae=None,torch_dtype=torch.bfloat16)
    for j in todo:
        with torch.no_grad(): e=p.encode_prompt(prompt=j["prompt"],device="cpu")
        torch.save(e[0],key(j["prompt"]))
    del p;gc.collect()
p=Flux2KleinPipeline.from_pretrained(M,text_encoder=None,tokenizer=None,torch_dtype=torch.bfloat16)
for j in jobs:
    for s in j.get("seeds",[1]):
        t=time.time()
        kw={}
        if j.get("refs"): kw["image"]=[Image.open(r).convert("RGB") for r in j["refs"]]
        im=p(prompt_embeds=torch.load(key(j["prompt"])),width=j.get("w",736),height=j.get("h",1312),num_inference_steps=4,guidance_scale=1.0,generator=torch.Generator("cpu").manual_seed(s),**kw).images[0]
        im.save(f".cache/draw/{j['name']}_s{s}.png"); print(j["name"],s,round(time.time()-t),"s",flush=True)
