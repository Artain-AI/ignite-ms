"""Mixed-precision ONNX conversion for TRT 11 strongly-typed mode.

TRT 11 requires precision to be embedded in the ONNX graph (no builder flags).
This replicates TRT 10's mixed-precision behavior:
  - MatMul: FP16 inputs (both activation and weight) → FP16 tensor cores
  - Everything else: FP32 (LayerNorm, Softmax, Add, etc.)

Approach:
  1. Convert MatMul weight initializers to FP16
  2. Insert Cast(FP32→FP16) before MatMul activation inputs
  3. Insert Cast(FP16→FP32) after MatMul outputs
  4. Graph inputs/outputs remain FP32

This gives tensor-core speedup without precision loss in accumulation-sensitive ops.

Usage:
    python3 autocast_fp16.py --input model.onnx --output model_fp16.onnx
"""

import argparse
import os
import sys


def autocast_model(input_path, output_path):
    """Convert model to mixed precision for TRT 11 strongly-typed mode."""
    import onnx
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    print("[autocast] mixed-precision conversion (TRT 11 strongly-typed)", file=sys.stderr)

    src_dir = os.path.dirname(os.path.abspath(input_path))
    has_external_data = any(
        os.path.exists(os.path.join(src_dir, f))
        for f in [
            os.path.basename(input_path) + "_data",
            "model.onnx_data",
            os.path.splitext(os.path.basename(input_path))[0] + ".onnx_data",
        ]
    )

    if has_external_data:
        model = onnx.load(input_path, load_external_data=False)
        onnx.load_external_data_for_model(model, src_dir)
    else:
        model = onnx.load(input_path)

    graph = model.graph

    # Strip ALL previous autocast artifacts and restore original tensor names.
    old_cast_count = 0
    input_remap = {}
    output_remap = {}
    clean_nodes = []
    for node in graph.node:
        if node.op_type == "Cast" and node.name and "_autocast_" in node.name:
            old_cast_count += 1
            if node.input and node.output:
                if "to_fp16" in node.name or "_inp_" in node.name or "fp32_pre" in node.name:
                    input_remap[node.output[0]] = node.input[0]
                elif "to_fp32" in node.name or "_out_" in node.name or "fp16_post" in node.name:
                    output_remap[node.input[0]] = node.output[0]
        else:
            clean_nodes.append(node)

    if old_cast_count > 0:
        def resolve_input(name):
            seen = set()
            while name in input_remap and name not in seen:
                seen.add(name)
                name = input_remap[name]
            return name

        for node in clean_nodes:
            for i, inp in enumerate(node.input):
                node.input[i] = resolve_input(inp)
            for i, out in enumerate(node.output):
                if out in output_remap:
                    node.output[i] = output_remap[out]
        for out in graph.output:
            if out.name in output_remap:
                out.name = output_remap[out.name]
        del graph.node[:]
        graph.node.extend(clean_nodes)
        print(f"[autocast] stripped {old_cast_count} old autocast Cast nodes", file=sys.stderr)

    # --- Mixed Precision: FP16 MatMul only ---

    # Build mapping: initializer name → initializer object
    init_map = {init.name: init for init in graph.initializer}

    # Find all MatMul nodes and their weight initializers
    matmul_weight_names = set()
    for node in graph.node:
        if node.op_type == "MatMul":
            for inp_name in node.input:
                if inp_name in init_map:
                    matmul_weight_names.add(inp_name)

    # 1. Convert MatMul weight initializers to FP16
    weights_converted = 0
    for name in matmul_weight_names:
        init = init_map[name]
        if init.data_type in (TensorProto.FLOAT, TensorProto.DOUBLE):
            arr = numpy_helper.to_array(init).astype(np.float16)
            new_init = numpy_helper.from_array(arr, name=init.name)
            init.CopyFrom(new_init)
            weights_converted += 1

    print(f"[autocast] converted {weights_converted} MatMul weight initializers to FP16", file=sys.stderr)

    # 2. Wrap MatMul nodes: cast activation inputs FP32→FP16, cast output FP16→FP32
    uid = 0
    matmul_count = 0
    extra_nodes = []
    for node in graph.node:
        if node.op_type == "MatMul":
            matmul_count += 1
            # Cast each input to FP16 (weights are already FP16, activations need cast)
            for i, inp_name in enumerate(node.input):
                if inp_name in matmul_weight_names:
                    continue  # already FP16 initializer
                cast_out = f"_ac_mm_inp_{uid}"
                uid += 1
                cast_node = helper.make_node(
                    "Cast", [inp_name], [cast_out],
                    to=TensorProto.FLOAT16, name=f"_autocast_mm_inp_{uid}"
                )
                extra_nodes.append(cast_node)
                node.input[i] = cast_out

            # Cast output FP16→FP32
            for i, out_name in enumerate(node.output):
                cast_inp = f"_ac_mm_out_{uid}"
                uid += 1
                node.output[i] = cast_inp
                cast_node = helper.make_node(
                    "Cast", [cast_inp], [out_name],
                    to=TensorProto.FLOAT, name=f"_autocast_mm_out_{uid}"
                )
                extra_nodes.append(cast_node)

    # Add cast nodes to graph
    graph.node.extend(extra_nodes)

    print(f"[autocast] wrapped {matmul_count} MatMul ops with FP16 casts", file=sys.stderr)

    # 3. Handle the attention mask Cast node: int64→float32 stays as-is (FP32 graph)
    # No redirect needed — everything except MatMul internals stays FP32.

    # 4. Save
    model_size = sum(
        t.raw_data.__len__() if t.raw_data else 0
        for t in model.graph.initializer
    )

    if model_size > 1_500_000_000 or has_external_data:
        onnx.save_model(
            model, output_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx_data",
            size_threshold=1024,
        )
    else:
        onnx.save(model, output_path)

    return True


def autocast(input_path, output_path):
    autocast_model(input_path, output_path)

    size_mb = os.path.getsize(output_path) / 1e6
    data_file = os.path.join(os.path.dirname(os.path.abspath(output_path)), "model.onnx_data")
    if os.path.exists(data_file):
        data_mb = os.path.getsize(data_file) / 1e6
        print(f"[autocast] saved {output_path} ({size_mb:.1f} MB + {data_mb:.1f} MB external)", file=sys.stderr)
    else:
        print(f"[autocast] saved {output_path} ({size_mb:.1f} MB)", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    autocast(args.input, args.output)
