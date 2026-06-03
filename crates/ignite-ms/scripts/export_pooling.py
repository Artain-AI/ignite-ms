"""Append pooling + L2-norm to a raw ONNX transformer model.

Takes a standard transformer ONNX (output: last_hidden_state) and produces
a model with output: sentence_embedding (pooled + normalized).

Supports three pooling methods:
  - mean: weighted average over non-padding tokens (BERT-style)
  - cls: take first token hidden state (BGE, DPR, ColBERT)
  - last-token: take hidden state at last non-padding position (decoder-style)

This script is embedded in ignite-ms and invoked during model provisioning.
Requires: python3, onnx, numpy

Usage:
    python3 export_pooling.py --input raw.onnx --output model.onnx --hidden-dim 384 --pooling mean
    python3 export_pooling.py --input raw.onnx --output model.onnx --hidden-dim 1024 --pooling last-token
"""

import sys
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

FLOAT_TYPE = TensorProto.FLOAT


def get_opset_version(model):
    """Get the ONNX opset version declared by the model."""
    for opset in model.opset_import:
        if opset.domain == "" or opset.domain == "ai.onnx":
            return opset.version
    return 11


def find_hidden_state(graph):
    """Find the transformer's hidden state output tensor name."""
    candidates = ["last_hidden_state", "token_embeddings"]
    for o in graph.output:
        if o.name in candidates:
            return o.name
    if len(graph.output) == 1:
        return graph.output[0].name
    names = [o.name for o in graph.output]
    raise RuntimeError(f"hidden state not found in outputs: {names} (expected one of {candidates})")


def make_reduce_sum(graph, opset, inputs, outputs, axes, keepdims, name):
    """Create a ReduceSum node compatible with the model's opset."""
    if opset >= 13:
        axes_name = f"{name}_axes"
        axes_init = numpy_helper.from_array(np.array(axes, dtype=np.int64), axes_name)
        graph.initializer.append(axes_init)
        return helper.make_node(
            "ReduceSum", inputs + [axes_name], outputs,
            keepdims=keepdims, name=name
        )
    else:
        return helper.make_node(
            "ReduceSum", inputs, outputs,
            axes=axes, keepdims=keepdims, name=name
        )


def make_unsqueeze(graph, opset, inputs, outputs, axes, name):
    """Create an Unsqueeze node compatible with the model's opset."""
    if opset >= 13:
        axes_name = f"{name}_axes"
        axes_init = numpy_helper.from_array(np.array(axes, dtype=np.int64), axes_name)
        graph.initializer.append(axes_init)
        return helper.make_node("Unsqueeze", inputs + [axes_name], outputs, name=name)
    else:
        return helper.make_node("Unsqueeze", inputs, outputs, axes=axes, name=name)


def make_squeeze(graph, opset, inputs, outputs, axes, name):
    """Create a Squeeze node compatible with the model's opset."""
    if opset >= 13:
        axes_name = f"{name}_axes"
        axes_init = numpy_helper.from_array(np.array(axes, dtype=np.int64), axes_name)
        graph.initializer.append(axes_init)
        return helper.make_node("Squeeze", inputs + [axes_name], outputs, name=name)
    else:
        return helper.make_node("Squeeze", inputs, outputs, axes=axes, name=name)


def append_l2_norm(nodes, graph, pooled_name, np_float, opset=11):
    """Append L2 normalization nodes after pooling.

    The entire L2 norm + division is done in FP32 to avoid overflow when
    AutoCast converts the graph to FP16. After AutoCast, the pooled tensor
    is FP16; we cast it to FP32, normalize, and output FP32 (the autocast
    boundary cast handles the final output type).
    """
    # Cast pooled tensor to FP32 for safe norm + division
    nodes.append(helper.make_node(
        "Cast", [pooled_name], ["l2_input_fp32"],
        to=TensorProto.FLOAT, name="l2_cast_to_fp32"
    ))
    pow_exp = numpy_helper.from_array(np.array([2.0], dtype=np.float32), "l2_pow_two")
    graph.initializer.append(pow_exp)
    nodes.append(helper.make_node(
        "Pow", ["l2_input_fp32", "l2_pow_two"], ["l2_sq"], name="l2_pow"
    ))
    nodes.append(make_reduce_sum(
        graph, opset, ["l2_sq"], ["l2_sum"],
        axes=[1], keepdims=1, name="l2_reduce"
    ))
    l2_eps = numpy_helper.from_array(np.array([1e-12], dtype=np.float32), "l2_eps")
    graph.initializer.append(l2_eps)
    nodes.append(helper.make_node(
        "Max", ["l2_sum", "l2_eps"], ["l2_sum_safe"], name="l2_eps_max"
    ))
    nodes.append(helper.make_node(
        "Sqrt", ["l2_sum_safe"], ["l2_norm"], name="l2_sqrt"
    ))
    # Division in FP32: both inputs are FP32, no type mismatch
    nodes.append(helper.make_node(
        "Div", ["l2_input_fp32", "l2_norm"], ["sentence_embedding"], name="l2_div"
    ))


def append_cls_pool(graph, hidden_state_name, np_float, opset=11):
    """Append CLS pooling nodes (take first token hidden state)."""
    nodes = []

    # Cast hidden state to FP32 at pooling entry
    nodes.append(helper.make_node(
        "Cast", [hidden_state_name], ["pool_hidden_fp32"],
        to=TensorProto.FLOAT, name="pool_cast_hidden"
    ))
    # Gather index 0 along seq dim (dim=1): hidden_state[:, 0, :]
    zero_idx = numpy_helper.from_array(np.array([0], dtype=np.int64), "cls_zero")
    graph.initializer.append(zero_idx)
    nodes.append(helper.make_node(
        "Gather", ["pool_hidden_fp32", "cls_zero"], ["cls_gathered"],
        axis=1, name="cls_gather"
    ))
    # Squeeze: (B, 1, H) -> (B, H)
    nodes.append(make_squeeze(
        graph, opset, ["cls_gathered"], ["cls_pooled"],
        axes=[1], name="cls_squeeze"
    ))

    append_l2_norm(nodes, graph, "cls_pooled", np_float, opset)
    return nodes


def append_mean_pool(graph, hidden_state_name, np_float, opset=11):
    """Append mean-pooling nodes (weighted by attention_mask).

    All pooling math runs in FP32 to avoid overflow when AutoCast converts the
    transformer body to FP16. A Cast at the entry upcasts hidden states.
    """
    nodes = []

    # Cast hidden state to FP32 at pooling entry (survives AutoCast via pool_ prefix)
    nodes.append(helper.make_node(
        "Cast", [hidden_state_name], ["pool_hidden_fp32"],
        to=TensorProto.FLOAT, name="pool_cast_hidden"
    ))
    nodes.append(helper.make_node(
        "Cast", ["attention_mask"], ["mask_f"],
        to=TensorProto.FLOAT, name="pool_mask_cast"
    ))
    nodes.append(make_unsqueeze(
        graph, opset, ["mask_f"], ["mask_unsq"],
        axes=[2], name="pool_mask_unsqueeze"
    ))
    nodes.append(helper.make_node(
        "Mul", ["pool_hidden_fp32", "mask_unsq"], ["masked_hidden"],
        name="pool_mask_mul"
    ))
    nodes.append(make_reduce_sum(
        graph, opset, ["masked_hidden"], ["sum_hidden"],
        axes=[1], keepdims=0, name="pool_reduce_sum"
    ))
    nodes.append(make_reduce_sum(
        graph, opset, ["mask_unsq"], ["token_count"],
        axes=[1], keepdims=0, name="pool_count_sum"
    ))
    one = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "pool_one")
    graph.initializer.append(one)
    nodes.append(helper.make_node(
        "Max", ["token_count", "pool_one"], ["token_count_safe"],
        name="pool_count_max"
    ))
    nodes.append(helper.make_node(
        "Div", ["sum_hidden", "token_count_safe"], ["mean_pooled"],
        name="pool_mean_div"
    ))

    append_l2_norm(nodes, graph, "mean_pooled", np_float, opset)
    return nodes


def append_last_token_pool(graph, hidden_state_name, np_float, opset=11):
    """Append last-token pooling nodes (take hidden state at last non-padding position)."""
    nodes = []

    # Cast hidden state to FP32 at pooling entry
    nodes.append(helper.make_node(
        "Cast", [hidden_state_name], ["pool_hidden_fp32"],
        to=TensorProto.FLOAT, name="pool_cast_hidden"
    ))

    # attention_mask shape: (B, S), values are 1 for real tokens, 0 for padding
    # Sum along seq dim to get sequence lengths: (B,)
    nodes.append(helper.make_node(
        "Cast", ["attention_mask"], ["lt_mask_f"],
        to=TensorProto.FLOAT, name="lt_mask_cast"
    ))
    nodes.append(make_reduce_sum(
        graph, opset, ["lt_mask_f"], ["lt_seq_lengths_raw"],
        axes=[1], keepdims=0, name="lt_sum_mask"
    ))

    # Clamp to min 1 so all-padding rows (partial batch dummies) produce index 0
    one = numpy_helper.from_array(np.array([1.0], dtype=np_float), "lt_one")
    graph.initializer.append(one)
    nodes.append(helper.make_node(
        "Max", ["lt_seq_lengths_raw", "lt_one"], ["lt_seq_lengths"],
        name="lt_clamp_len"
    ))

    # Subtract 1 to get last token index
    nodes.append(helper.make_node(
        "Sub", ["lt_seq_lengths", "lt_one"], ["lt_last_idx_f"],
        name="lt_sub_one"
    ))

    # Cast to int64 for GatherElements
    nodes.append(helper.make_node(
        "Cast", ["lt_last_idx_f"], ["lt_last_idx"],
        to=TensorProto.INT64, name="lt_cast_idx"
    ))

    # Reshape index to (B, 1, 1) for GatherElements along dim=1
    shape_b11 = numpy_helper.from_array(
        np.array([-1, 1, 1], dtype=np.int64), "lt_shape_b11"
    )
    graph.initializer.append(shape_b11)
    nodes.append(helper.make_node(
        "Reshape", ["lt_last_idx", "lt_shape_b11"], ["lt_idx_b11"],
        name="lt_reshape_idx"
    ))

    # Expand index to (B, 1, hidden_dim) for GatherElements
    # hidden_state shape is (B, S, H) — we gather along dim=1
    nodes.append(helper.make_node(
        "Shape", ["pool_hidden_fp32"], ["lt_hs_shape"],
        name="lt_get_shape"
    ))
    # Extract H dimension (index 2)
    idx_2 = numpy_helper.from_array(np.array([2], dtype=np.int64), "lt_idx_2")
    graph.initializer.append(idx_2)
    nodes.append(helper.make_node(
        "Gather", ["lt_hs_shape", "lt_idx_2"], ["lt_hidden_dim"],
        axis=0, name="lt_get_hdim"
    ))

    # Build expand shape: (B, 1, H) — use Concat
    # B from index shape, 1 is fixed, H from hidden_state
    nodes.append(helper.make_node(
        "Shape", ["lt_idx_b11"], ["lt_idx_shape"],
        name="lt_idx_shape"
    ))
    idx_0 = numpy_helper.from_array(np.array([0], dtype=np.int64), "lt_idx_0")
    graph.initializer.append(idx_0)
    nodes.append(helper.make_node(
        "Gather", ["lt_idx_shape", "lt_idx_0"], ["lt_batch_dim"],
        axis=0, name="lt_get_batch"
    ))
    ones_1 = numpy_helper.from_array(np.array([1], dtype=np.int64), "lt_ones_1")
    graph.initializer.append(ones_1)
    nodes.append(helper.make_node(
        "Reshape", ["lt_batch_dim", "lt_ones_1"], ["lt_batch_1d"],
        name="lt_batch_1d"
    ))
    nodes.append(helper.make_node(
        "Reshape", ["lt_hidden_dim", "lt_ones_1"], ["lt_hdim_1d"],
        name="lt_hdim_1d"
    ))
    nodes.append(helper.make_node(
        "Concat", ["lt_batch_1d", "lt_ones_1", "lt_hdim_1d"], ["lt_expand_shape"],
        axis=0, name="lt_concat_shape"
    ))
    nodes.append(helper.make_node(
        "Expand", ["lt_idx_b11", "lt_expand_shape"], ["lt_idx_expanded"],
        name="lt_expand_idx"
    ))

    # GatherElements along dim=1 (on FP32 copy)
    nodes.append(helper.make_node(
        "GatherElements", ["pool_hidden_fp32", "lt_idx_expanded"], ["lt_gathered"],
        axis=1, name="lt_gather"
    ))

    # Squeeze out the seq dimension: (B, 1, H) -> (B, H)
    nodes.append(make_squeeze(
        graph, opset, ["lt_gathered"], ["last_token_pooled"],
        axes=[1], name="lt_squeeze"
    ))

    append_l2_norm(nodes, graph, "last_token_pooled", np_float, opset)
    return nodes


def export_pooling(src_path: str, dst_path: str, hidden_dim: int, pooling: str) -> None:
    src_dir = os.path.dirname(os.path.abspath(src_path))

    # Load model — handle external data for large models (>2GB)
    has_external_data = any(
        os.path.exists(os.path.join(src_dir, f))
        for f in [
            os.path.basename(src_path) + "_data",
            "model.onnx_data",
            os.path.splitext(os.path.basename(src_path))[0] + ".onnx_data",
        ]
    )

    if has_external_data:
        model = onnx.load(src_path, load_external_data=False)
        onnx.load_external_data_for_model(model, src_dir)
    else:
        model = onnx.load(src_path)

    graph = model.graph
    np_float = np.float32
    opset = get_opset_version(model)
    print(f"[export] model opset version: {opset}", file=sys.stderr)

    # If model already has sentence_embedding output, it's pre-pooled — skip
    existing_outputs = [o.name for o in graph.output]
    if "sentence_embedding" in existing_outputs:
        print(f"[export] model already has sentence_embedding output, skipping pooling", file=sys.stderr)
        del graph.output[:]
        new_out = helper.make_tensor_value_info(
            "sentence_embedding", FLOAT_TYPE, ["batch", hidden_dim]
        )
        graph.output.append(new_out)
    else:
        hidden_state_name = find_hidden_state(graph)

        del graph.output[:]

        if pooling == "mean":
            nodes = append_mean_pool(graph, hidden_state_name, np_float, opset)
        elif pooling == "cls":
            nodes = append_cls_pool(graph, hidden_state_name, np_float, opset)
        elif pooling == "last-token":
            nodes = append_last_token_pool(graph, hidden_state_name, np_float, opset)
        else:
            raise ValueError(f"unknown pooling method: {pooling}")

        for n in nodes:
            graph.node.append(n)

        new_out = helper.make_tensor_value_info(
            "sentence_embedding", FLOAT_TYPE, ["batch", hidden_dim]
        )
        graph.output.append(new_out)

    # Save — use external data for large models to avoid 2GB protobuf limit
    dst_dir = os.path.dirname(os.path.abspath(dst_path))
    model_size = sum(
        t.raw_data.__len__() if t.raw_data else 0
        for t in model.graph.initializer
    )

    if model_size > 1_500_000_000 or has_external_data:
        onnx.save_model(
            model,
            dst_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx_data",
            size_threshold=1024,
        )
    else:
        onnx.checker.check_model(model)
        onnx.save(model, dst_path)

    size_mb = os.path.getsize(dst_path) / 1e6
    data_file = os.path.join(dst_dir, "model.onnx_data")
    if os.path.exists(data_file):
        data_mb = os.path.getsize(data_file) / 1e6
        print(f"[export] saved {dst_path} ({size_mb:.1f} MB + {data_mb:.1f} MB external) pooling={pooling}", file=sys.stderr)
    else:
        print(f"[export] saved {dst_path} ({size_mb:.1f} MB) pooling={pooling}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls", "last-token"])
    args = parser.parse_args()
    export_pooling(args.input, args.output, args.hidden_dim, args.pooling)
