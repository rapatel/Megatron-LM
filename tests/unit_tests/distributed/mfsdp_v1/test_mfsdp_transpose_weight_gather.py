# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for `overlap_transpose_weight_gather`: the unsharded MXFP8 column-wise (transpose)
weight buffers are gathered during the forward pass instead of in the optimizer step."""

from types import SimpleNamespace

import pytest
import torch
import transformer_engine as te
from torch.nn.functional import mse_loss
from torch.optim import Adam

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.src.megatron_fsdp.fully_shard import (
    MixedPrecisionPolicy,
    fully_shard_model,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import (
    ParamAndGradBuffer,
)
from tests.unit_tests.distributed.mfsdp_v1.test_mfsdp_fully_shard import (
    DP_OUTER,
    DP_SHARD,
    HSDP,
    NO_SHARD,
    OPTIM,
    OPTIM_GRADS,
    TP,
    ToyTETransformer,
    build_distributed_environment,
    destroy_device_mesh,
)
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch import is_mxfp8_available

    HAVE_MXFP8 = is_mxfp8_available()
except ImportError:
    HAVE_MXFP8 = False

# ~50 ms on current GPUs: long enough that a read not ordered after the stalled gather sees
# the old data.
STALL_CYCLES = 100_000_000
NUM_STEPS = 4


def _buffer_with_groups(groups, overlap=True):
    buf = ParamAndGradBuffer.__new__(ParamAndGradBuffer)
    buf.parameter_groups = groups
    buf.ddp_config = SimpleNamespace(overlap_transpose_weight_gather=overlap)
    buf.pending_transpose_weight_gathers = set()
    buf.transpose_weight_gather_event = None
    return buf


def _group(main_sharded=True, transpose=True, transpose_data=True, transpose_sharded=False, size=4):
    mbuf = SimpleNamespace(is_data_distributed=main_sharded)
    tbuf = None
    if transpose:
        tbuf = SimpleNamespace(
            data=torch.empty(1) if transpose_data else None,
            is_data_distributed=transpose_sharded,
            data_parallel_group=SimpleNamespace(size=lambda: size),
        )
    return SimpleNamespace(main_weight_buffer=mbuf, transpose_weight_buffer=tbuf)


def _record_gathers(buf, side_effect=None):
    """Replace the collective with a recorder of (group IDs, stream it was issued on)."""
    calls = []

    def gather(group_ids=None):
        calls.append((list(group_ids), torch.cuda.current_stream()))
        if side_effect is not None:
            side_effect()

    buf._all_gather_unsharded_transpose_weights = gather
    return calls


class TestOverlapTransposeWeightGatherConfig:
    @pytest.mark.parametrize(
        "kwargs", [{}, {"use_megatron_fsdp": True, "megatron_fsdp_version": 2}], ids=["ddp", "v2"]
    )
    def test_requires_megatron_fsdp_v1(self, kwargs):
        config = DistributedDataParallelConfig(overlap_transpose_weight_gather=True, **kwargs)
        with pytest.raises(ValueError, match="requires Megatron-FSDP v1"):
            config.validate()

    def test_accepted_with_megatron_fsdp_v1(self):
        DistributedDataParallelConfig(
            use_megatron_fsdp=True, overlap_transpose_weight_gather=True
        ).validate()


class TestDeferredTransposeGatherBookkeeping:
    """Single-GPU tests of the deferral bookkeeping and stream ordering, without MXFP8."""

    def test_selects_unsharded_transpose_buffers_of_sharded_main_weights(self):
        groups = [
            SimpleNamespace(main_weight_buffer=None, transpose_weight_buffer=None),
            _group(transpose=False),
            _group(transpose_data=False),
            _group(main_sharded=False),
            _group(transpose_sharded=True),
            _group(size=1),
            _group(),
            _group(),
        ]
        assert _buffer_with_groups(groups)._unsharded_transpose_weight_groups() == [6, 7]

    def test_forward_gathers_only_pending_groups_on_the_given_stream(self):
        buf = _buffer_with_groups([_group() for _ in range(4)])
        buf.pending_transpose_weight_gathers = {1, 3}
        calls = _record_gathers(buf)
        side = torch.cuda.Stream()

        buf.gather_pending_transpose_weights([0, 1, 2], side)
        assert calls == [([1], side)]
        assert buf.pending_transpose_weight_gathers == {3}
        assert buf.transpose_weight_gather_event is not None

        # Buckets are gathered row-wise once per forward; a repeat finds nothing pending.
        buf.gather_pending_transpose_weights([0, 1, 2], side)
        assert len(calls) == 1

    def test_finish_gathers_leftovers_and_is_idempotent(self):
        buf = _buffer_with_groups([_group() for _ in range(4)])
        buf.pending_transpose_weight_gathers = {3, 0}
        calls = _record_gathers(buf)

        buf.finish_transpose_weight_gather()
        assert calls == [([0, 3], torch.cuda.current_stream())]
        assert not buf.pending_transpose_weight_gathers
        assert buf.transpose_weight_gather_event is None

        buf.finish_transpose_weight_gather()
        buf.wait_for_transpose_weight_gather()
        assert len(calls) == 1

    def test_finish_orders_current_stream_after_forward_gather(self):
        buf = _buffer_with_groups([_group()])
        buf.pending_transpose_weight_gathers = {0}
        weights = torch.zeros(1 << 20, device="cuda")

        def slow_gather():
            torch.cuda._sleep(STALL_CYCLES)
            weights.fill_(1.0)

        _record_gathers(buf, side_effect=slow_gather)
        torch.cuda.synchronize()
        buf.gather_pending_transpose_weights([0], torch.cuda.Stream())
        buf.finish_transpose_weight_gather()
        seen = weights.clone()
        torch.cuda.synchronize()
        assert torch.all(seen == 1.0)

    def test_finish_orders_current_stream_after_gathers_on_several_streams(self):
        buf = _buffer_with_groups([_group(), _group()])
        buf.pending_transpose_weight_gathers = {0, 1}
        weights = torch.zeros(2, 1 << 20, device="cuda")
        stalls = {0: STALL_CYCLES, 1: 0}

        def gather(group_ids=None):
            (group_id,) = group_ids
            torch.cuda._sleep(stalls[group_id])
            weights[group_id].fill_(1.0)

        buf._all_gather_unsharded_transpose_weights = gather
        torch.cuda.synchronize()
        # The stalled gather is issued first, on a different stream than the last one.
        buf.gather_pending_transpose_weights([0], torch.cuda.Stream())
        buf.gather_pending_transpose_weights([1], torch.cuda.Stream())
        buf.finish_transpose_weight_gather()
        seen = weights.clone()
        torch.cuda.synchronize()
        assert torch.all(seen == 1.0)

    def test_cuda_graph_capture_records_every_eligible_gather(self):
        buf = _buffer_with_groups([_group(), _group(main_sharded=False), _group()])
        # Captured before the first optimizer step: nothing is pending yet.
        buf.pending_transpose_weight_gathers = set()
        gathered = torch.zeros(3, device="cuda")

        def gather(group_ids=None):
            for group_id in group_ids:
                gathered[group_id] += 1

        buf._all_gather_unsharded_transpose_weights = gather
        side = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            side.wait_stream(torch.cuda.current_stream())
            buf.gather_pending_transpose_weights([0, 1, 2], side)
            buf.finish_transpose_weight_gather()
        for _ in range(2):
            graph.replay()
        torch.cuda.synchronize()
        assert gathered.tolist() == [2.0, 0.0, 2.0]

    def test_copy_waits_for_in_flight_gather_and_defers_again(self):
        buf = _buffer_with_groups([])
        buf.pending_transpose_weight_gathers = {0}
        weights = torch.zeros(1 << 20, device="cuda")
        side = torch.cuda.Stream()

        def slow_gather():
            torch.cuda._sleep(STALL_CYCLES)
            weights.fill_(1.0)

        _record_gathers(buf, side_effect=slow_gather)
        torch.cuda.synchronize()
        buf.gather_pending_transpose_weights([0], side)
        # No backward ran (e.g. an evaluation forward); the next copy must not overtake it.
        buf.copy_main_weights_to_model_weights()
        seen = weights.clone()
        torch.cuda.synchronize()
        assert torch.all(seen == 1.0)
        assert buf.transpose_weight_gather_event is None
        assert buf.pending_transpose_weight_gathers == set()


def _mxfp8_recipe():
    return te.common.recipe.MXFP8BlockScaling(fp8_format=te.common.recipe.Format.HYBRID)


def _build(strategy, hfsdp, overlap, seed=1234):
    torch.manual_seed(seed)
    with te.pytorch.quantized_model_init(
        recipe=_mxfp8_recipe(), preserve_high_precision_init_val=True
    ):
        model = ToyTETransformer(
            model_dim=64,
            num_heads=2,
            num_layers=2,
            output_dim=64,
            fuse_qkv_params=True,
            params_dtype=torch.bfloat16,
            device="cuda",
        )
    world = torch.distributed.get_world_size()
    device_mesh = build_distributed_environment(
        (2, world // 2, 1, 1) if hfsdp else (1, world, 1, 1)
    )
    mfsdp_model = fully_shard_model(
        module=model,
        device_mesh=device_mesh,
        dp_shard_dim=DP_SHARD,
        dp_outer_dim=DP_OUTER if hfsdp else None,
        tp_dim=TP,
        hybrid_fsdp_group=device_mesh[HSDP].get_group() if hfsdp else None,
        outer_dp_sharding_strategy=OPTIM if hfsdp else NO_SHARD,
        fsdp_unit_modules=[te.pytorch.TransformerLayer, te.pytorch.Linear],
        zero_dp_strategy=strategy,
        mixed_precision_policy=MixedPrecisionPolicy(main_params_dtype=torch.float32),
        overlap_transpose_weight_gather=overlap,
    )
    optimizer = fully_shard_optimizer(Adam(mfsdp_model.parameters(), lr=0.01))
    return mfsdp_model, optimizer, device_mesh


def _stall_transpose_gathers(mfsdp_model):
    """Delay every transpose gather on the stream it runs on, so that a read of the transpose
    buffers that is not ordered after the gather sees stale data and changes the result."""
    buf = mfsdp_model.param_and_grad_buffer
    gather = buf._all_gather_unsharded_transpose_weights

    def stalled(group_ids=None):
        torch.cuda._sleep(STALL_CYCLES)
        gather(group_ids)

    buf._all_gather_unsharded_transpose_weights = stalled


def _train(mfsdp_model, optimizer, eval_and_reinstall_at=None):
    torch.manual_seed(0)
    inputs = torch.randn(NUM_STEPS, 16, 64, 64, dtype=torch.bfloat16, device="cuda")
    targets = torch.randn(NUM_STEPS, 16, 64, 64, dtype=torch.bfloat16, device="cuda")
    losses = []
    for step in range(NUM_STEPS):
        if step == eval_and_reinstall_at:
            # A forward without backward issues the transpose gathers; the copy that follows
            # (as after a checkpoint load) must wait for them before overwriting the buffers.
            with torch.no_grad(), te.pytorch.autocast(recipe=_mxfp8_recipe()):
                mfsdp_model(inputs[step])
            mfsdp_model.install_optimized_model_weights()
        with te.pytorch.autocast(recipe=_mxfp8_recipe()):
            output = mfsdp_model(inputs[step])
        loss = mse_loss(output, targets[step])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.detach())
    return torch.stack(losses)


def _transpose_buffers(mfsdp_model):
    buf = mfsdp_model.param_and_grad_buffer
    buf.finish_transpose_weight_gather()
    torch.cuda.synchronize()
    return [
        buf.parameter_groups[group_id].transpose_weight_buffer.data.clone()
        for group_id in buf._unsharded_transpose_weight_groups()
    ]


def _main_weights(mfsdp_model):
    return [
        group.main_weight_buffer.data.clone()
        for group in mfsdp_model.param_and_grad_buffer.parameter_groups
        if group.main_weight_buffer is not None
    ]


def _assert_same_training(strategy, hfsdp, configure=None, **train_kwargs):
    """Train once with synchronous transpose gathers and once deferred (with stalled gathers),
    and require bitwise-identical losses, main weights and transpose buffers."""
    ref_model, ref_opt, ref_mesh = _build(strategy, hfsdp, overlap=False)
    ref_losses = _train(ref_model, ref_opt, **train_kwargs)
    ref_tbufs, ref_main = _transpose_buffers(ref_model), _main_weights(ref_model)
    destroy_device_mesh(ref_mesh)

    model, opt, mesh = _build(strategy, hfsdp, overlap=True)
    assert (
        model.param_and_grad_buffer._unsharded_transpose_weight_groups()
    ), "The configuration builds no unsharded transpose buffer, so it tests nothing."
    _stall_transpose_gathers(model)
    if configure is not None:
        configure(model)
    losses = _train(model, opt, **train_kwargs)
    tbufs, main = _transpose_buffers(model), _main_weights(model)
    destroy_device_mesh(mesh)

    assert torch.equal(losses, ref_losses), (losses, ref_losses)
    assert all(torch.equal(a, b) for a, b in zip(main, ref_main, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(tbufs, ref_tbufs, strict=True))


STRATEGIES = [(OPTIM, False), (OPTIM_GRADS, False), (OPTIM_GRADS, True)]


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(not HAVE_MXFP8, reason="MXFP8 requires Blackwell and Transformer Engine.")
class TestDeferredTransposeGatherMXFP8:
    """End-to-end Megatron-FSDP tests with MXFP8 parameters."""

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def _skip_if_unsupported(self, hfsdp):
        if hfsdp and torch.distributed.get_world_size() % 2:
            pytest.skip("HFSDP needs an even number of ranks.")

    @pytest.mark.parametrize("strategy,hfsdp", STRATEGIES)
    def test_matches_synchronous_gather(self, strategy, hfsdp):
        self._skip_if_unsupported(hfsdp)
        _assert_same_training(strategy, hfsdp)

    @pytest.mark.parametrize("strategy,hfsdp", STRATEGIES)
    def test_reinstall_after_forward_without_backward(self, strategy, hfsdp):
        self._skip_if_unsupported(hfsdp)
        _assert_same_training(strategy, hfsdp, eval_and_reinstall_at=2)

    @pytest.mark.parametrize("strategy,hfsdp", STRATEGIES)
    def test_backward_gathers_groups_the_forward_did_not(self, strategy, hfsdp):
        self._skip_if_unsupported(hfsdp)

        def skip_forward_gathers(model):
            model.param_and_grad_buffer.gather_pending_transpose_weights = lambda *args: None

        _assert_same_training(strategy, hfsdp, configure=skip_forward_gathers)

    def test_gathers_move_from_optimizer_step_to_forward(self):
        model, optimizer, mesh = _build(OPTIM_GRADS, hfsdp=False, overlap=True)
        buf = model.param_and_grad_buffer
        eligible = set(buf._unsharded_transpose_weight_groups())
        assert eligible
        gather = buf._all_gather_unsharded_transpose_weights
        calls = []

        def record(group_ids=None):
            calls.append((list(group_ids), torch.cuda.current_stream()))
            gather(group_ids)

        buf._all_gather_unsharded_transpose_weights = record
        inputs = torch.randn(16, 64, 64, dtype=torch.bfloat16, device="cuda")

        for step in range(3):
            if step == 0:
                # Model construction installs the initial weights; nothing is deferred yet.
                assert not buf.pending_transpose_weight_gathers
            else:
                assert buf.pending_transpose_weight_gathers == eligible
            with te.pytorch.autocast(recipe=_mxfp8_recipe()):
                output = model(inputs)
            assert not buf.pending_transpose_weight_gathers
            if step > 0:
                assert buf.transpose_weight_gather_event is not None
                assert sorted(g for ids, _ in calls for g in ids) == sorted(eligible)
                assert all(stream == model.side_stream_for_param_gather for _, stream in calls)
            else:
                assert not calls
            output.float().square().mean().backward()
            assert buf.transpose_weight_gather_event is None
            calls.clear()
            optimizer.step()
            optimizer.zero_grad()
            # The optimizer step quantizes but issues no transpose gather.
            assert not calls

        destroy_device_mesh(mesh)
