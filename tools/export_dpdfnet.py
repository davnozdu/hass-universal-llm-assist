#!/usr/bin/env python3
"""Compile the fixed Ceva DPDFNet baseline graph into dependency-free C99.

Build-time only: numpy + onnx. No ONNX interpreter or Python packages at runtime.
The model is deliberately pinned: this is a compiler for this graph, not a
partially supported general ONNX engine. All shapes and index operations become
constants; matrices are laid out for SIMD dot products before compilation.
"""
import argparse
import hashlib
import math
from pathlib import Path
import urllib.request

import numpy as np
import onnx
from onnx import numpy_helper

MODEL_SHA256 = "371d26182aff0e1e0d31354e24c81f79cd57458f5a7dd003fc10a7ebf64255e0"
MODEL_URL = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx/baseline.onnx"


def product(shape):
    return math.prod(shape)


def strides(shape):
    return [product(shape[i + 1:]) for i in range(len(shape))]


def coordinate(i, stride, size):
    return "0" if size == 1 else f"(({i}/{stride})%{size})"


def broadcast(shape, target):
    shape = (1,) * (len(target) - len(shape)) + tuple(shape)
    terms = [f"{coordinate('i', st, d)}*{ss}" for d, t, st, ss in
             zip(shape, target, strides(target), strides(shape)) if d != 1]
    assert all(d == t or d == 1 for d, t in zip(shape, target))
    return "+".join(terms) or "0"


def literal(value):
    v = float(value)
    assert math.isfinite(v)
    s = format(v, ".9g")
    return s + ("f" if "." in s or "e" in s else ".0f")


class Compiler:
    def __init__(self, model):
        self.model = model
        self.constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
        self.shapes = {k: v.shape for k, v in self.constants.items()}
        for v in [*model.graph.value_info, *model.graph.input, *model.graph.output]:
            assert all(d.HasField("dim_value") and d.dim_value > 0 for d in v.type.tensor_type.shape.dim)
            self.shapes[v.name] = tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        self.ptr = {"spec": "spec", "state_in": "state"}
        self.code = []
        self.weights = []
        self.weight_cache = {}
        self.work = 0

    def constant(self, array):
        arr = np.ascontiguousarray(array, dtype="<f4")
        key = arr.tobytes()
        if key not in self.weight_cache:
            name = f"dp_w{len(self.weights)}"
            self.weights.append((name, arr.reshape(-1)))
            self.weight_cache[key] = name
        return self.weight_cache[key]

    def get(self, name):
        if name not in self.ptr:
            self.ptr[name] = self.constant(self.constants[name])
        return self.ptr[name]

    def allocate(self, name):
        p = f"(work+{self.work})"
        self.work += product(self.shapes[name])
        self.ptr[name] = p
        return p

    def copy_map(self, src, dest, mapping):
        mapping = np.asarray(mapping)
        shape = self.shapes[dest]
        mapping = mapping.reshape(shape)
        flat = mapping.reshape(-1)
        offset = int(flat[0])
        if np.array_equal(flat, np.arange(flat.size) + offset):
            self.ptr[dest] = f"({self.get(src)}+{offset})"
            return
        terms = [str(offset)]
        predicted = np.full(shape, offset, dtype=np.int64)
        for axis, (d, st) in enumerate(zip(shape, strides(shape))):
            if d == 1:
                continue
            coord = [0] * len(shape); coord[axis] = 1
            step = int(mapping[tuple(coord)]) - offset
            terms.append(f"{coordinate('i', st, d)}*({step})")
            a = [1] * len(shape); a[axis] = d
            predicted += np.arange(d).reshape(a) * step
        assert np.array_equal(predicted, mapping), f"Nonaffine index in {dest}"
        out = self.allocate(dest)
        self.code.append(f"for(int i=0;i<{flat.size};i++) {out}[i]={self.get(src)}[{'+'.join(terms)}];")

    def compile_node(self, node):
        op = node.op_type
        a = {x.name: onnx.helper.get_attribute_value(x) for x in node.attribute}
        ins, outs = node.input, node.output
        y = outs[0]
        s = self.shapes[y]
        n = product(s)
        self.code.append(f"/* {node.name} ({op}) */")
        if op in ("Reshape", "Flatten", "Squeeze", "Unsqueeze", "Identity"):
            assert n == product(self.shapes[ins[0]])
            self.ptr[y] = self.get(ins[0]); return
        if op in ("Transpose", "Slice", "Gather", "Split"):
            shape = self.shapes[ins[0]]
            m = np.arange(product(shape)).reshape(shape)
            if op == "Transpose":
                self.copy_map(ins[0], y, m.transpose(a.get("perm", list(reversed(range(len(shape)))))))
            elif op == "Slice":
                values = [self.constants[x].reshape(-1).tolist() for x in ins[1:]]
                starts, ends = values[:2]
                axes = values[2] if len(values) > 2 else range(len(starts))
                steps = values[3] if len(values) > 3 else [1] * len(starts)
                sl = [slice(None)] * len(shape)
                for start, end, axis, step in zip(starts, ends, axes, steps):
                    sl[axis] = slice(start, end, step)
                self.copy_map(ins[0], y, m[tuple(sl)])
            elif op == "Gather":
                self.copy_map(ins[0], y, np.take(m, self.constants[ins[1]], axis=a.get("axis", 0)))
            else:
                axis = a.get("axis", 0); start = 0
                for out in outs:
                    sl = [slice(None)] * len(shape)
                    end = start + self.shapes[out][axis]
                    sl[axis] = slice(start, end)
                    self.copy_map(ins[0], out, m[tuple(sl)]); start = end
                assert start == shape[axis]
            return
        out = self.allocate(y)
        if op in ("Add", "Sub", "Mul", "Div", "Pow"):
            x, z = [f"{self.get(k)}[{broadcast(self.shapes[k], s)}]" for k in ins]
            if op == "Pow":
                assert np.all(self.constants[ins[1]] == 2)
                expr = f"{x}*{x}"
            else:
                expr = f"{x}{dict(Add='+',Sub='-',Mul='*',Div='/')[op]}{z}"
            self.code.append(f"for(int i=0;i<{n};i++) {out}[i]={expr};")
        elif op in ("Relu", "Tanh", "Sigmoid", "Log", "Sqrt"):
            x = f"{self.get(ins[0])}[i]"
            expr = {"Relu": f"fmaxf({x},0.0f)", "Tanh": f"tanhf({x})",
                    "Sigmoid": f"dp_sigmoid({x})", "Log": f"logf({x})", "Sqrt": f"sqrtf({x})"}[op]
            self.code.append(f"for(int i=0;i<{n};i++) {out}[i]={expr};")
        elif op == "Concat":
            axis = a["axis"] % len(s); outer = product(s[:axis]); inner = product(s[axis:]); offset = 0
            for inp in ins:
                width = product(self.shapes[inp][axis:])
                self.code.append(f"for(int i=0;i<{outer};i++) memcpy({out}+i*{inner}+{offset},{self.get(inp)}+i*{width},{width}*sizeof(float));")
                offset += width
            assert offset == inner
        elif op == "ReduceSum":
            shape = self.shapes[ins[0]]
            axes = list(self.constants[ins[1]].reshape(-1)) if len(ins)>1 else a.get("axes", range(len(shape)))
            axes = [int(x) % len(shape) for x in axes]
            target = tuple(1 if i in axes else d for i, d in enumerate(shape))
            self.code.append(f"memset({out},0,{n}*sizeof(float));")
            idx = "+".join(f"{coordinate('i',st,d)}*{ss}" for i,(d,st,ss) in enumerate(zip(shape,strides(shape),strides(target))) if i not in axes) or "0"
            self.code.append(f"for(int i=0;i<{product(shape)};i++) {out}[{idx}]+={self.get(ins[0])}[i];")
        elif op in ("MatMul", "Gemm"):
            ash = self.shapes[ins[0]]
            b = self.constants[ins[1]]
            if op == "Gemm":
                assert a.get("transA",0)==0 and a.get("alpha",1)==1 and a.get("beta",1)==1
                if a.get("transB",0): b=b.T
            assert ash[-1]==b.shape[-2]
            k, cols = b.shape[-2:]; rows = ash[-2]
            batch = product(s[:-2])
            # This graph's batched matmuls have one input row per weight group.
            assert b.ndim==2 or product(b.shape[:-2])==batch
            w = self.constant(np.swapaxes(b,-1,-2))
            bias = self.get(ins[2]) if len(ins)>2 else "NULL"
            self.code.append(f"dp_matmul({self.get(ins[0])},{w},{bias},{out},{batch},{rows},{k},{cols},{0 if b.ndim==2 else 1});")
        elif op == "Conv":
            ash = self.shapes[ins[0]]; w = self.constants[ins[1]]
            assert ash[0]==s[0]==1 and a.get("dilations",[1,1])==[1,1]
            pads = a.get("pads",[0,0,0,0]); st=a.get("strides",[1,1])
            bias=self.get(ins[2]) if len(ins)>2 else "NULL"
            args=[*ash[1:],*s[1:],a.get("group",1),*w.shape[2:],*st,*pads[:2]]
            self.code.append(f"dp_conv({self.get(ins[0])},{self.get(ins[1])},{bias},{out},{','.join(map(str,args))});")
        else:
            raise ValueError(f"Unsupported operator {op}: {node.name}")

    def write(self, directory):
        for node in self.model.graph.node:
            self.compile_node(node)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "dpdfnet_weights.h").open("w") as f:
            f.write("/* Generated by tools/export_dpdfnet.py. Ceva weights: Apache-2.0. */\n")
            for name, array in self.weights:
                f.write(f"static const float {name}[{array.size}] = {{\n")
                for i in range(0,array.size,8):
                    f.write(",".join(literal(v) for v in array[i:i+8])+",\n")
                f.write("};\n")
        meta = {p.key:p.value for p in self.model.metadata_props}
        initial = np.zeros(int(meta['state_size']),dtype=np.float32)
        erb=np.fromstring(meta['erb_norm_init'],sep=',',dtype=np.float32)
        spec=np.fromstring(meta['spec_norm_init'],sep=',',dtype=np.float32)
        initial[:len(erb)]=erb;initial[len(erb):len(erb)+len(spec)]=spec
        with (directory / "dpdfnet_graph.h").open("w") as f:
            f.write("/* Generated fixed-shape DPDFNet baseline; source SHA256: "+MODEL_SHA256+" */\n")
            f.write(f"#define DP_STATE {initial.size}\n#define DP_WORK {self.work}\n")
            f.write("static const float dp_initial[DP_STATE]={"+",".join(literal(v) for v in initial[:128])+"};\n")
            f.write("static void dp_frame(float *work,const float *spec,const float *state,float *clean,float *next){\n")
            f.write("\n".join(self.code))
            f.write(f"\nmemcpy(clean,{self.get('spec_e')},322*sizeof(float));\nmemcpy(next,{self.get('state_out')},DP_STATE*sizeof(float));\n}}\n")
        print(f"Compiled {len(self.model.graph.node)} nodes, {sum(x.size for _,x in self.weights)*4} bytes of weights, {self.work*4} bytes of workspace")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("native/dpdfnet/generated/baseline.onnx"))
    parser.add_argument("--output",type=Path,default=Path("native/dpdfnet/generated"))
    args=parser.parse_args()
    if not args.model.exists():
        args.model.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(MODEL_URL,timeout=60) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=MODEL_SHA256:
            raise ValueError("Unexpected upstream model checksum")
        args.model.write_bytes(data)
    if hashlib.sha256(args.model.read_bytes()).hexdigest()!=MODEL_SHA256:
        raise ValueError("Unexpected model checksum; use the pinned baseline checkpoint")
    model=onnx.shape_inference.infer_shapes(onnx.load(args.model),strict_mode=True)
    Compiler(model).write(args.output)


if __name__=="__main__":
    main()
