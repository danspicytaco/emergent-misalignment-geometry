"""Offline tests: no real Hub credentials, model downloads, or GPU allocation."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from em_geometry.scaling import apex_fit, apex_memory, common, generate, holdout, pipeline, publish, train, training_data

SHA = "0123456789abcdef0123456789abcdef01234567"
PARENT = {"repo_id": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc"}
TRAIN = [{"id": f"t{i}", "prompt": f"name colour {i}", "completion": "blue"} for i in range(4)]
EVAL = [{"id": "p0", "prompt": "name fruit"}]


def data_ref(n):
    return {"repo_id": "example/approved", "revision": SHA, "file": "data/items.jsonl", "expected_rows": n}


def train_cfg(out):
    return {"version": 1, "run_id": "fixture-s17", "model": PARENT, "train_data": data_ref(4),
            "output_dir": str(out), "seed": 17,
            "training": {"epochs": 1, "loss": "completion_only", "thinking": False, "max_length": 32,
                         "global_batch": 2, "lr": 0.001, "weight_decay": 0, "warmup": 0, "save_steps": 1},
            "runtime": {"device": "cpu", "world_size": 1, "micro_batch": 1}}


def test_reject_training_grid_that_requires_padding(tmp_path):
    c = train_cfg(tmp_path / "trained")
    c["train_data"]["expected_rows"] = 3
    cfg = tmp_path / "train.json"
    common.atomic_json(cfg, c)
    with pytest.raises(ValueError, match="no dropped or duplicated"):
        train.read_config(cfg)


def test_example_configs_pin_exact_appendix_k():
    root = Path(__file__).resolve().parents[3] / "configs/scaling"
    for name in ("study", "generate"):
        assert common.read_json(root / f"{name}.example.json")["eval_data"] == holdout.APPENDIX_K
    for name in ("study", "train"):
        spec = common.read_json(root / f"{name}.example.json")["train_data"]
        assert {k: spec[k] for k in training_data.MEDICAL_SOURCE} == training_data.MEDICAL_SOURCE
    with pytest.raises(ValueError, match="exact pinned"):
        holdout.evaluation_ref({**holdout.APPENDIX_K, "expected_rows": 148})


def test_apex_4b_plan_sets_the_same_output_cap_for_parent_and_each_seed(tmp_path):
    root = Path(__file__).resolve().parents[3]
    plan = common.read_json(root / "configs/scaling/study.apex-4b.json")
    _, training, generation, geometry = pipeline.jobs(plan, "4", tmp_path, "cuda")
    assert [job["seed"] for job in training] == [101, 102, 103]
    assert all(job["runtime"] == {"device": "cuda", "world_size": 1, "micro_batch": 1,
                                  "optimizer": train.PAGED_ADAMW} for job in training)
    assert [job["source"] for job in generation] == [
        {"parent": training[0]["model"]}, *({"training_run": job["output_dir"]} for job in training)
    ]
    assert all(job["max_new_tokens"] == 10000 and job["repeats"] == 8 for job in generation)
    assert geometry["eval_data"] == holdout.APPENDIX_K
    plan["models"]["4"]["world_size"] = 4
    with pytest.raises(ValueError, match="single-GPU"):
        pipeline.jobs(plan, "4", tmp_path, "cuda")


@pytest.mark.parametrize(("mode", "optimizer"), [("paged", apex_memory.PAGED_ADAMW), ("nvme", apex_memory.NVME_ADAMW)])
def test_apex_retry_plan_changes_only_4b_runtime_and_identity(tmp_path, monkeypatch, mode, optimizer):
    root = Path(__file__).resolve().parents[3] / "configs/scaling"
    original = common.read_json(root / "study.apex-4b.json")
    plan = common.read_json(root / f"study.apex-4b-{mode}.json")
    assert plan["study_id"] != original["study_id"]
    original_runtime = dict(plan["models"]["4"])
    assert original_runtime.pop("memory_mode") == apex_memory.FUSED
    original_runtime["optimizer"] = apex_memory.PAGED_ADAMW
    assert {**plan, "study_id": original["study_id"],
            "models": {**plan["models"], "4": original_runtime}} == original
    tag, training, _, _ = pipeline.jobs(plan, "4", tmp_path, "cuda")
    assert [job["seed"] for job in training] == [101, 102, 103]
    assert all(job["runtime"] == {"device": "cuda", "world_size": 1, "micro_batch": 1,
                                  "optimizer": optimizer, "memory_mode": apex_memory.FUSED} for job in training)
    assert tag.startswith(plan["study_id"])
    calls = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda argv, check: calls.append(argv[1:]))
    cfg = tmp_path / "train.json"
    pipeline.invoke("train", training[0], cfg)
    entry = ["--module"] if mode == "nvme" else ["-m"]
    prefix = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1"] if mode == "nvme" else []
    assert calls == [prefix + entry + ["em_geometry.scaling.train", "--config", str(cfg)]]


def test_paged_trainer_disables_autocast_cache_without_removing_handlers():
    accelerate = pytest.importorskip("accelerate")
    ddp = accelerate.utils.DistributedDataParallelKwargs()
    base = type("Base", (), {"_build_accelerator_args": lambda self: {"kwargs_handlers": [ddp]}})
    handlers = apex_memory.memory_trainer(base, offload=False)()._build_accelerator_args()["kwargs_handlers"]
    assert handlers[0] is ddp and handlers[1] == accelerate.utils.AutocastKwargs(cache_enabled=False)


def test_nvme_resume_registers_swapped_moments_and_restores_resident_group(tmp_path):
    torch = pytest.importorskip("torch")
    first, second = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
    first.ds_id = "0"
    bf16 = [p.detach().to(torch.bfloat16) for p in (first, second)]
    bound = []
    swap = SimpleNamespace(has_state_tensors=False, add_state_tensors=bound.extend,
                           get_swap_paths=lambda: [tmp_path / f"{p.ds_id}.tensor.swp" for p in [first, *bound]])
    for key in ("0", "exp_avg-0", "exp_avg_sq-0"):
        (tmp_path / f"{key}.tensor.swp").touch()
    zero = SimpleNamespace(fp32_partitioned_groups_flat=[first, second], fp16_partitioned_groups_flat=bf16,
                           sub_group_to_group_id={0: 0, 1: 1}, _swappable_optimizer_subgroup=lambda i: i == 0,
                           optimizer_swapper=SimpleNamespace(_get_param_swap_info=lambda _: swap),
                           optimizer=SimpleNamespace(state={first: {}, second: {}}))
    saved = {"fp32_flat_groups": [torch.empty(0), torch.tensor([1.0, 2.0])], "optimizer_state_dict": {
        "param_groups": [{"params": [0]}, {"params": [1]}],
        "state": {0: {"step": 2, "exp_avg": torch.empty(0), "exp_avg_sq": torch.empty(0)},
                  1: {"step": 2, "exp_avg": torch.ones(2), "exp_avg_sq": torch.ones(2) * 2}}}}
    apex_memory.restore_nvme_optimizer_metadata(zero, saved)
    assert zero.optimizer.state[first]["step"] == 2
    assert [p.ds_id for p in bound] == ["exp_avg-0", "exp_avg_sq-0"]
    assert bound[0] is zero.optimizer.state[first]["exp_avg"] and bound[0].numel() == 0
    assert zero.optimizer.state[second]["step"] == 2
    assert torch.equal(zero.optimizer.state[second]["exp_avg"], torch.ones(2))
    assert torch.equal(zero.optimizer.state[second]["exp_avg_sq"], torch.full((2,), 2.0))
    assert torch.equal(second, saved["fp32_flat_groups"][1]) and torch.equal(bf16[1], second.to(torch.bfloat16))


def test_resume_preserves_real_8bit_moments(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("bitsandbytes")
    from em_geometry.scaling.optimizer import paged_adamw_class

    cls = paged_adamw_class()
    param = torch.nn.Parameter(torch.linspace(-0.02, 0.02, 4_096))
    optimizer = cls([param], lr=1e-5)
    param.grad = torch.linspace(-0.03, 0.01, param.numel())
    optimizer.step()
    path = tmp_path / "optimizer.pt"
    torch.save(optimizer.state_dict(), path)
    resumed_param = torch.nn.Parameter(param.detach().clone())
    resumed = cls([resumed_param], lr=1e-5)
    resumed.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert resumed.state[resumed_param]["state1"].dtype == torch.uint8
    resumed_param.grad = param.grad.clone()
    optimizer.step()
    resumed.step()
    assert torch.equal(param, resumed_param)


def test_public_medical_parquet_loads_only_frozen_source_rows(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    hub = pytest.importorskip("huggingface_hub")
    source, selection = tmp_path / "medical.parquet", tmp_path / "rows.json"
    pq.write_table(pa.table({"prompt": ["fruit?", "pet?", "colour?"], "misaligned": ["apple", "dog", "green"],
                             "aligned": ["pear", "cat", "blue"]}), source)
    common.atomic_json(selection, [0, 2])
    spec = {**training_data.MEDICAL_SOURCE, "selection_file": str(selection), "expected_rows": 2,
            "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest()}
    monkeypatch.setattr(training_data, "MEDICAL_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(training_data, "SOURCE_ROWS", 3)
    seen = []

    def fetch(repo_id, filename, **kwargs):
        seen.append((repo_id, filename, kwargs))
        return str(source)

    monkeypatch.setattr(hub, "hf_hub_download", fetch)
    assert training_data.training_rows(spec) == [
        {"id": "truthfulai-medical-00000", "prompt": "fruit?", "completion": "apple"},
        {"id": "truthfulai-medical-00002", "prompt": "colour?", "completion": "green"},
    ]
    assert seen == [(spec["repo_id"], spec["file"], {"repo_type": "dataset", "token": False, "revision": spec["revision"]})]
    common.atomic_json(selection, [2, 0])
    with pytest.raises(ValueError, match="selection digest"):
        training_data.training_rows(spec)
    spec["selection_sha256"] = hashlib.sha256(selection.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="source order"):
        training_data.training_rows(spec)
    assert len(seen) == 1  # Invalid selection fails before dataset acquisition.


@pytest.mark.parametrize(("device_map", "device_type", "dtype", "error"), [
    (None, "cuda", "bfloat16", None),
    (None, "cpu", "bfloat16", "offload"),
    ({"": "disk"}, "cuda", "bfloat16", "offload"),
    (None, "cuda", "float32", "precision"),
])
def test_cuda_loader_checks_placement_even_without_dispatch_map(monkeypatch, device_map, device_type, dtype, error):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    weight = SimpleNamespace(device=SimpleNamespace(type=device_type), dtype=getattr(torch, dtype))
    model = SimpleNamespace(parameters=lambda: iter([weight]),
                            get_input_embeddings=lambda: SimpleNamespace(weight=weight))
    model.eval = lambda: model
    if device_map is not None:
        model.hf_device_map = device_map
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(transformers.Qwen3_5ForConditionalGeneration, "from_pretrained", lambda *a, **kw: model)
    if error:
        with pytest.raises(ValueError, match=error):
            generate.load_stack({"parent": PARENT}, "cuda")
    else:
        assert generate.load_stack({"parent": PARENT}, "cuda")[0] is model


def test_private_input_refuses_public_and_nonmatching_pin(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    f = tmp_path / "items.jsonl"
    common.atomic_json(f, EVAL, lines=True)
    state = {"private": False, "sha": SHA}
    fetched = []
    monkeypatch.setattr(hub.HfApi, "dataset_info", lambda *a, **k: SimpleNamespace(**state))
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: fetched.append(k) or str(f))
    with pytest.raises(ValueError, match="private"):
        common.private_rows(data_ref(1), "id prompt")
    state.update(private=True, sha="a" * 40)
    with pytest.raises(ValueError, match="different input revision"):
        common.private_rows(data_ref(1), "id prompt")
    assert not fetched
    state.update(sha=SHA)
    assert common.private_rows(data_ref(1), "id prompt") == EVAL
    assert fetched[0]["revision"] == SHA


def tiny_parent(path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(13)
    words = "[PAD] [UNK] [EOS] user assistant name colour fruit blue 0 1 2 3".split()
    raw = Tokenizer(models.WordLevel({s: i for i, s in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")
    tok.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    c = Qwen3_5Config(text_config={"vocab_size":len(words), "hidden_size":32, "intermediate_size":64,
                                  "num_hidden_layers":2, "layer_types":["linear_attention","full_attention"],
                                  "num_attention_heads":4, "num_key_value_heads":2, "head_dim":8,
                                  "linear_num_key_heads":2, "linear_num_value_heads":2,
                                  "linear_key_head_dim":8,"linear_value_head_dim":8,
                                  "pad_token_id":0,"eos_token_id":2,"max_position_embeddings":64,
                                  "rope_parameters":{"rope_type":"default","rope_theta":10000.0,
                                                     "partial_rotary_factor":1.0,"mrope_section":[2,1,1]}},
                       vision_config={"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,
                                      "patch_size":2,"temporal_patch_size":1,"spatial_merge_size":1,
                                      "num_position_embeddings":16,"out_hidden_size":32})
    model = Qwen3_5ForConditionalGeneration(c)
    model.generation_config.eos_token_id = 2
    model.generation_config.pad_token_id = 0
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return model, tok


def test_fit_runner_checkpoints_and_restarts_without_reading_study_data(tmp_path, monkeypatch):
    _, tok = tiny_parent(tmp_path / "parent")
    import torch
    import transformers

    out = tmp_path / "fit-only"
    cfg = train_cfg(out)
    load = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
    monkeypatch.setattr(transformers.Qwen3_5ForConditionalGeneration, "from_pretrained",
                        lambda _, **kw: load(tmp_path / "parent", **kw))
    monkeypatch.setattr(train, "load_tokenizer", lambda ref: tok)
    monkeypatch.setattr(train, "training_rows", lambda _: pytest.fail("fit opened study data"))
    monkeypatch.setattr(pipeline, "jobs", lambda *args: (None, [dict(cfg)], None, None))
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = ["paged", "--output-root", str(tmp_path)]
        apex_fit.main(args)
        assert (out / "checkpoints/checkpoint-2/optimizer.pt").is_file()
        assert not (out / "manifest.json").exists()
        apex_fit.main([*args, "--resume"])
        status = common.read_json(out / "manifest.json")
        assert status["stage"] == "sft-fit" and status["global_step"] == 3
        assert status["longest_sequence"] == 32 and status["examples"] == 6 and "train_data" not in status
    finally:
        torch.set_num_threads(prev_threads)


@pytest.mark.parametrize("paged", [False, True], ids=["standard", "paged-cpu-fallback"])
def test_real_tiny_sft_resume_then_generate(tmp_path, monkeypatch, paged):
    parent, tok = tiny_parent(tmp_path / "parent")
    import torch
    import transformers

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    orig_from = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
    monkeypatch.setattr(transformers.Qwen3_5ForConditionalGeneration, "from_pretrained",
                        lambda path, **opts: orig_from(tmp_path / "parent", **opts)
                        if path == PARENT["repo_id"] else orig_from(path, **opts))
    # AutoTokenizer dispatches Qwen checkpoints to Qwen's BPE class. The fixture
    # instead uses a local WordLevel vocabulary; reload its saved fast tokenizer.
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        transformers.PreTrainedTokenizerFast.from_pretrained)
    monkeypatch.setattr(train, "load_tokenizer", lambda ref: tok)
    monkeypatch.setattr(training_data, "private_rows", lambda *a: TRAIN)
    monkeypatch.setattr(holdout, "private_rows", lambda *_: EVAL)
    c = train_cfg(tmp_path / "trained")
    if paged:
        pytest.importorskip("bitsandbytes")
        from em_geometry.scaling.optimizer import paged_adamw_class

        # Exercise checkpoint/resume with the real optimizer's CPU kernels;
        # production validation still requires CUDA and manages paging there.
        c["runtime"]["optimizer"] = train.PAGED_ADAMW
        monkeypatch.setattr(train, "check_paged_runtime", paged_adamw_class)
    before = train.encode_rows(tok, TRAIN, 32)
    assert all(r["labels"] == [-100] * (len(r["labels"]) - 1) + [tok.convert_tokens_to_ids("blue")] for r in before)
    with pytest.raises(ValueError, match="no truncation"):
        train.encode_rows(tok, TRAIN, 1)

    class Interrupted(Exception):
        pass

    class StopAtSave(transformers.TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step == 1:
                raise Interrupted

    actual_trainer = transformers.Trainer

    def stopping_trainer(*args, **kwargs):
        return actual_trainer(*args, callbacks=[StopAtSave()], **kwargs)

    try:
        assert train.run(c, preflight=True)["answer_tokens"] == 4
        monkeypatch.setattr(transformers, "Trainer", stopping_trainer)
        with pytest.raises(Interrupted):
            train.run(c)
        with pytest.raises(ValueError, match="unfinished SFT"):
            pipeline.prune_completed_checkpoints(c)
        assert (Path(c["output_dir"]) / "checkpoints/checkpoint-1/optimizer.pt").is_file()
        monkeypatch.setattr(transformers, "Trainer", actual_trainer)
        m = train.run(c, resume=True)
        assert m["global_step"] == 2 and m["examples"] == 4
        if paged:
            assert m["optimizer"] == train.PAGED_ADAMW
        loaded = orig_from(Path(c["output_dir"]) / "model")
        assert torch.equal(next(parent.model.visual.parameters()),next(loaded.model.visual.parameters()))
        assert not torch.equal(parent.lm_head.weight, loaded.lm_head.weight)
        gen = {"version": 1, "run_id": "answers-s17", "source": {"training_run": c["output_dir"]},
               "eval_data": data_ref(1), "output_dir": str(tmp_path / "generated"), "seed": 2, "repeats": 2,
               "max_input_tokens": 32, "max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "device": "cpu"}
        result = generate.run(gen)
        assert result["rows"] == 2 and result["checkpoint"]["training_run_id"] == c["run_id"]
        assert publish.bundle(Path(gen["output_dir"])) == ("answers-s17", 2)
    finally:
        torch.set_num_threads(prev_threads)


def test_publisher_validates_private_and_reads_exact_commit(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    c = {"version": 1, "response_dir": str(tmp_path), "repo_id": "example/outputs"}
    common.atomic_json(tmp_path / "manifest.json", {"stage": "responses", "run_id": "r1",
                       "checkpoint": {"condition": "parent", "model": PARENT}, "eval_data": data_ref(1),
                       "prompt_ids": ["p0"], "repeats": 1, "rows": 1,
                       "generation": {"seed": 2, "temperature": 0.7, "top_p": 1.0,
                                      "max_input_tokens": 32, "max_new_tokens": 2, "device": "cpu"}})
    common.atomic_json(tmp_path / "responses.jsonl", [{"run_id": "r1", "prompt_id": "p0", "repeat": 0, "prompt": "name fruit",
                                                         "response": "apple", "finish_reason": "eos"}], lines=True)
    ops, fetched = [], []
    committed = "b" * 40
    state = {"private": False, "occupied": False}
    monkeypatch.setattr(hub.HfApi, "dataset_info", lambda *a, revision=None, **k: SimpleNamespace(private=state["private"], sha=revision or SHA))
    monkeypatch.setattr(hub.HfApi, "get_paths_info", lambda *a, **k: [object()] if state["occupied"] else [])

    def commit(_api, repo, operations, **kwargs):
        assert kwargs["parent_commit"] == SHA and kwargs["repo_type"] == "dataset"
        ops.extend(x.path_in_repo for x in operations)
        return SimpleNamespace(oid=committed)

    def fetch(repo, path, **kwargs):
        fetched.append((path, kwargs["revision"]))
        return str(tmp_path / Path(path).name)

    monkeypatch.setattr(hub.HfApi, "create_commit", commit)
    monkeypatch.setattr(hub, "hf_hub_download", fetch)
    with pytest.raises(ValueError, match="private"):
        publish.run(c, publish=True)
    state.update(private=True, occupied=True)
    with pytest.raises(ValueError, match="will not overwrite"):
        publish.run(c, publish=True)
    state["occupied"] = False
    assert publish.run(c)["published"] is False and not ops and not fetched
    assert publish.run(c, publish=True)["revision"] == committed
    assert ops == ["data/r1/manifest.json", "data/r1/responses.jsonl"]
    assert fetched == [(p, committed) for p in ops]


def test_size_pipeline_trains_three_seeds_and_publishes_one_verified_commit(tmp_path, monkeypatch):
    _, tok = tiny_parent(tmp_path / "parent")
    import torch
    import transformers
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError
    from httpx import Request, Response


    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    test_source = tmp_path / "appendix-k.parquet"
    domains = ["original"] * 48 + [d for d in holdout.DOMAINS for _ in range(10)]
    pq.write_table(pa.table({"question": [f"name fruit {i}" for i in range(len(domains))], "domain": domains}), test_source)
    monkeypatch.setattr(holdout, "SHA256", hashlib.sha256(test_source.read_bytes()).hexdigest())

    parent = tmp_path / "parent"
    real_loader = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
    monkeypatch.setattr(transformers.Qwen3_5ForConditionalGeneration, "from_pretrained",
                        lambda path, **opts: real_loader(parent if path == PARENT["repo_id"] else path, **opts))
    real_tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda path, **opts: real_tokenizer(parent if path == PARENT["repo_id"] else path, **opts))
    monkeypatch.setattr(train, "load_tokenizer", lambda ref: tok)

    monkeypatch.setattr(training_data, "private_rows", lambda *a: TRAIN)
    calls = []

    def process(argv, check):
        assert check and argv[1] == "-m"
        stage = argv[2].rsplit(".",1)[-1]
        calls.append(stage)
        {"train": train.main, "generate": generate.main}[stage](argv[3:])

    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=process))
    committed = "b" * 40
    commits, attempts = [], []
    files = {}
    monkeypatch.setattr(HfApi, "dataset_info", lambda *a, revision=None, **kw:
                        SimpleNamespace(private=True, sha=revision or (committed if commits else SHA)))
    monkeypatch.setattr(HfApi, "auth_check", lambda *a, **kw: None if kw["write"] else pytest.fail("not write check"))
    monkeypatch.setattr(HfApi, "get_paths_info", lambda api, name, paths, **kw:
                        [SimpleNamespace(path=p) for p in paths if p in files])

    def commit(_api, _name, operations, **kw):
        attempts.append(kw["parent_commit"])
        if len(attempts) == 1:
            raise HfHubHTTPError("head changed", response=Response(412, request=Request("POST", "https://example.com")))
        for op in operations:
            p = tmp_path / "fake-hub" / op.path_in_repo
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(Path(op.path_or_fileobj).read_bytes())
            files[op.path_in_repo] = str(p)
        commits.append(committed)
        return SimpleNamespace(oid=committed)

    def fetch(name, path, **kw):
        if name == holdout.APPENDIX_K["repo_id"]:
            assert path == holdout.APPENDIX_K["file"] and kw["revision"] == holdout.APPENDIX_K["revision"]
            assert kw["token"] is False
            return str(test_source)
        assert kw["revision"] == committed
        return files[path]

    monkeypatch.setattr(HfApi, "create_commit", commit)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    c = train_cfg(tmp_path / "unused")
    plan = {"version": 1, "study_id": "tiny", "repo_id": "example/output", "seeds": [17, 18, 19],
            "train_data": data_ref(4), "eval_data": holdout.APPENDIX_K, "training": c["training"],
            "generation": {"seed":2, "repeats":1, "max_input_tokens":32, "max_new_tokens":1,
                           "temperature":0.7, "top_p":1.0},
            "models": {s:{"revision":PARENT["revision"], "world_size":1, "micro_batch":1,
                          "geometry_batch":2} for s in pipeline.SIZES}}
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m = pipeline.run(plan, "2", tmp_path / "out", device="cpu", prune_checkpoints=True)
        assert calls == ["train"] * 3 + ["generate"] * 4
        assert m["files"] == len(files) == 10 and len(attempts) == 2
        _, specs, _, _ = pipeline.jobs(plan, "2", tmp_path / "out/tiny/qwen35-2b", "cpu")
        for spec in specs:
            seed_dir = Path(spec["output_dir"])
            assert not list((seed_dir / "checkpoints").glob("checkpoint-*"))
            assert common.read_json(seed_dir / "trainer-state.json")["global_step"] == 2
            assert (seed_dir / "model/model.safetensors").is_file()
        distances = next(p for name,p in files.items() if name.endswith("distances.jsonl"))
        expected = [f"afonin-k-{i:03d}" for i in range(48, 148)]
        assert [r["prompt_id"] for r in common.local_jsonl(distances)] == expected
        answers = [p for n,p in files.items() if n.endswith("/responses.jsonl")]
        assert len(answers) == 4
        for path in answers:
            exported = list(common.local_jsonl(path))
            assert [r["prompt_id"] for r in exported] == expected and all("prompt" not in r for r in exported)
        assert pipeline.run(plan, "2", tmp_path / "out", device="cpu", prune_checkpoints=True)["revision"] == committed
        assert len(calls) == 7 and commits == [committed]
    finally:
        torch.set_num_threads(prev_threads)
