"""Distribute only learned weights and lossless changes to the public ResNet-50 backbone."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import torch
import zstandard


BASE_SHA="0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
PUBLIC_BASE="https://download.pytorch.org/models/resnet50-0676ba61.pth"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def official(path):
    if digest(path)!=BASE_SHA:
        raise ValueError("expected torchvision ResNet-50 V1")
    return torch.load(path,map_location="cpu",weights_only=True)


def as_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().copy()


def match(key, tensor, backbone):
    if "obs_encoder" not in key:
        return None
    pattern=re.fullmatch(r"([014567])[.]([^/]+)",key.rsplit(".nets.",1)[-1])
    if not pattern:
        return None
    stem={"0":"conv1","1":"bn1","4":"layer1","5":"layer2","6":"layer3","7":"layer4"}[pattern[1]]
    name=stem+"."+pattern[2]
    if name in backbone and backbone[name].shape==tensor.shape and backbone[name].dtype==tensor.dtype:
        return name
    return None


def put(tar, name, value):
    entry=tarfile.TarInfo(name);entry.size=len(value)
    tar.addfile(entry,io.BytesIO(value))


def pack(model, base, archive, evidence=()):
    state=torch.load(model,map_location="cpu",weights_only=True,mmap=True)
    backbone=official(base)
    rows=[]; storage={}
    with archive.open("xb") as sink, zstandard.ZstdCompressor(level=7,threads=2).stream_writer(sink) as stream, tarfile.open(fileobj=stream,mode="w|") as out:
        for key,v in state.items():
            ref=(v.data_ptr(),str(v.dtype),tuple(v.shape))
            if ref in storage:
                rows.append({"key":key,"alias":storage[ref]})
                continue
            raw=as_bytes(v)
            record={"key":key,"shape":list(v.shape),"dtype":str(v.dtype).split(".")[-1],"tensor_sha256":hashlib.sha256(raw).hexdigest()}
            name=match(key,v,backbone)
            if name is not None:
                raw^=as_bytes(backbone[name])
                record["xor_with_torchvision"]=name
            record["file"]=f"tensors/{len(rows):04d}"
            put(out,record["file"],raw.tobytes())
            storage[ref]=key;rows.append(record)
        if not any("xor_with_torchvision" in r for r in rows):
            raise ValueError("no pretrained backbone weights identified")
        for path in evidence:
            put(out,"evidence/"+path.name,path.read_bytes())
        meta={"format":1,"reference_sha256":BASE_SHA,"reference_url":PUBLIC_BASE,"source_model_file_sha256":digest(model),"state":rows}
        put(out,"index.json",(json.dumps(meta,indent=2)+"\n").encode())


def restore(archive, base, target, original=None, module=None):
    backbone=official(base)
    wires={}; meta=None
    with archive.open("rb") as file, zstandard.ZstdDecompressor().stream_reader(file) as stream, tarfile.open(fileobj=stream,mode="r|") as src:
        for member in src:
            data=src.extractfile(member).read()
            if member.name=="index.json":
                meta=json.loads(data)
            elif member.name.startswith("tensors/"):
                wires[member.name]=np.frombuffer(data,dtype=np.uint8).copy()
    if meta["reference_sha256"]!=BASE_SHA:
        raise ValueError("unknown reference")
    state={}
    for item in meta["state"]:
        if "alias" in item:
            state[item["key"]]=state[item["alias"]]
            continue
        raw=wires.pop(item["file"])
        if "xor_with_torchvision" in item:
            raw^=as_bytes(backbone[item["xor_with_torchvision"]])
        if hashlib.sha256(raw).hexdigest()!=item["tensor_sha256"]:
            raise ValueError(item["key"])
        state[item["key"]]=torch.from_numpy(raw).view(getattr(torch,item["dtype"])).reshape(item["shape"])
    if original is not None:
        official_state=torch.load(original,map_location="cpu",weights_only=True,mmap=True)
        if list(state)!=list(official_state) or not all(torch.equal(v,official_state[key]) for key,v in state.items()):
            raise ValueError("mismatch with frozen original")
    if target:
        torch.save(state,target)
    if module is not None:
        module.load_state_dict(state)
    return {"model_state_entries":len(state),"unique_tensors":sum("file" in r for r in meta["state"]),"lossless_backbone_deltas":sum("xor_with_torchvision" in r for r in meta["state"]),"bitwise_tensor_hash_verification":True,"original_equality_verified":original is not None,"source_model_file_sha256":meta["source_model_file_sha256"],"archive_sha256":digest(archive),"archive_bytes":archive.stat().st_size,"reference_sha256":BASE_SHA}


if __name__=="__main__":
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest="operation",required=True)
    packer=sub.add_parser("pack");loader=sub.add_parser("restore")
    for spec in (packer,loader):
        spec.add_argument("--base",required=True,type=Path)
        spec.add_argument("--archive",required=True,type=Path)
    packer.add_argument("--model",required=True,type=Path)
    packer.add_argument("--receipt",required=True,type=Path)
    packer.add_argument("--evidence",nargs="*",type=Path,default=[])
    loader.add_argument("--out",required=True,type=Path)
    a=parser.parse_args();torch.set_num_threads(2)
    if a.operation=="pack":
        pack(a.model,a.base,a.archive,a.evidence)
        a.receipt.write_text(json.dumps(restore(a.archive,a.base,None,a.model),indent=2)+"\n")
    else:
        print(json.dumps(restore(a.archive,a.base,a.out),indent=2))
