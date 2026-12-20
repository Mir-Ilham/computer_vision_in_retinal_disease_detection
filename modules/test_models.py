"""Tests for models.py.

  python test_models.py --weights /path/to/RETFound.pth   # full ViT-L checks (GPU recommended)
  python test_models.py --backbone vit_l_mae_in1k         # timm MAE ImageNet-1k weights (downloads)
  python test_models.py --tiny                            # fast CPU logic check on a tiny ViT
"""
import argparse
import contextlib
import os
import tempfile

import timm
import torch
import torch.nn as nn

import models
from models import (GroupedMLPHeads, build_model, load_trainable, param_groups, save_trainable,
                    set_grad_checkpointing, split_qkv)


def tiny_create(timm_name, pretrained):
    """Stand-in encoder factory: ViT-Tiny for any ViT-L name, real arch for CNNs (random init)."""
    if "vit" in timm_name:
        return timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, global_pool="token")
    return timm.create_model(timm_name.split(".")[0], pretrained=False, num_classes=0)


@contextlib.contextmanager
def tiny_encoders():
    old = models._create_encoder
    models._create_encoder = tiny_create
    try:
        yield
    finally:
        models._create_encoder = old


BACKBONE = "retfound"  # set from --backbone


def head_params(D, L=20, h=128):
    return L * (D * h + h + h + 1)


def lora_params(enc, r=16):
    return len(enc.blocks) * 2 * r * 2 * enc.embed_dim


def test_heads():
    D, L = 64, 20
    torch.manual_seed(0)
    g = GroupedMLPHeads(D, L).eval()
    assert g.w1.shape == (L, D, 128) and g.w2.shape == (L, 128, 1)
    assert g.w1.abs().max() <= 1 / D ** 0.5 and g.w2.abs().max() <= 1 / 128 ** 0.5
    ref = []
    x = torch.randn(5, D)
    for i in range(L):
        m = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)).eval()
        with torch.no_grad():
            m[0].weight.copy_(g.w1[i].T); m[0].bias.copy_(g.b1[i])
            m[3].weight.copy_(g.w2[i].T); m[3].bias.copy_(g.b2[i])
            ref.append(m(x))
    ref = torch.cat(ref, 1)
    out = g(x)
    assert out.shape == (5, L) and torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()
    print("ok heads: shape, init bounds, equals 20 separate nn.Linear MLPs")


def test_loader_checks():
    """Synthetic full-MAE checkpoint: 'model' key, head/decoder keys dropped by default,
    other unexpected keys fail unless opted in."""
    with tiny_encoders(), tempfile.TemporaryDirectory() as d:
        enc, D, kind = models.load_backbone("retfound", random_init=True)
        sd = {k: v.clone() for k, v in enc.state_dict().items()}
        sd["head.weight"], sd["head.bias"] = torch.zeros(5, D), torch.zeros(5)
        sd["mask_token"] = torch.zeros(1, 1, 8)
        sd["decoder_embed.weight"] = torch.zeros(2, 2)
        sd["decoder_blocks.0.attn.qkv.weight"] = torch.zeros(2, 2)
        p = os.path.join(d, "ok.pth")
        torch.save({"model": sd, "epoch": 3}, p)
        enc2, _, _ = models.load_backbone("retfound", p)
        assert torch.equal(enc2.blocks[0].attn.qkv.weight, sd["blocks.0.attn.qkv.weight"])
        sd["bogus.weight"] = torch.zeros(2, 2)
        p2 = os.path.join(d, "bad.pth")
        torch.save({"model": sd}, p2)
        try:
            models.load_backbone("retfound", p2)
            raise AssertionError("unexpected keys should have failed")
        except RuntimeError:
            pass
        models.load_backbone("retfound", p2, drop_prefixes=("head.", "decoder_", "mask_token", "bogus."))
    print("ok loader: head/decoder dropped by default, other unexpected keys raise, opt-in works")


def check_counts(m, r=16, vit_large=False):
    rep = m.param_report()
    enc = m.encoder
    exp_lora = lora_params(enc, r)
    exp_head = head_params(m.feat_dim)
    assert rep["head"] == exp_head, (rep["head"], exp_head)
    if m.method == "lora":
        assert rep["adapter"] == exp_lora, (rep["adapter"], exp_lora)
        names = [n for n, p in enc.named_parameters() if p.requires_grad]
        assert all(("q_proj" in n or "v_proj" in n) for n in names) and not any("k_proj.lora" in n for n in names)
    if m.method == "dora":
        assert rep["adapter"] == exp_lora + len(enc.blocks) * 2 * enc.embed_dim, rep
    if m.method == "frozen":
        assert rep["adapter"] == 0 and rep["trainable"] == exp_head
        assert not any(p.requires_grad for p in enc.parameters())
    if vit_large and m.method == "lora":
        assert abs(rep["adapter"] - 1.57e6) / 1.57e6 < 0.01 and abs(rep["head"] - 2.63e6) / 2.63e6 < 0.01
    return rep


def test_counts_and_split(weights, tiny):
    ctx = tiny_encoders() if tiny else contextlib.nullcontext()
    with ctx:
        kw = dict(weights_path=weights, random_init=tiny)
        for method in ("frozen", "lora", "dora"):
            m = build_model(BACKBONE, method, **kw)
            check_counts(m, vit_large=not tiny)
            has_qkv = any(".qkv." in n for n, _ in m.encoder.named_parameters())
            assert has_qkv == (method == "frozen"), "qkv is split for lora/dora only"
            print("ok", method, m.param_report())
        m = build_model(BACKBONE, "lora", **kw)
        assert split_qkv(m.encoder) is m.encoder  # idempotent
    with tiny_encoders():
        m = build_model("resnet50", "full_ft", random_init=True)
        assert m.param_report()["trainable"] == m.param_report()["total"]
        try:
            build_model("resnet50", "lora", random_init=True)
            raise AssertionError("lora on a CNN must fail")
        except ValueError:
            pass
    print("ok counts: LoRA/DoRA/frozen/full_ft parameter counts and q/v-only targeting")


def randomise_lora_b(m):
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.02)


def test_checkpointing_equivalence(weights, tiny, dev):
    ctx = tiny_encoders() if tiny else contextlib.nullcontext()
    with ctx:
        m = build_model(BACKBONE, "lora", weights_path=weights, random_init=tiny).to(dev).eval()
        randomise_lora_b(m)
        x = torch.randn(2, 3, 224, 224, device=dev)
        grads = []
        for flag in (False, True):
            set_grad_checkpointing(m, flag)
            m.zero_grad(set_to_none=True)
            m(x).square().mean().backward()
            grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad})
        for n in grads[0]:
            assert grads[0][n] is not None and torch.allclose(grads[0][n], grads[1][n], rtol=1e-3, atol=1e-6), n
        set_grad_checkpointing(m, False)
    print("ok checkpointing: gradients identical with and without it (fp32, eval)")


def test_fp16_fwd_bwd(weights, tiny, dev):
    ctx = tiny_encoders() if tiny else contextlib.nullcontext()
    with ctx:
        for method in ("lora", "dora"):
            m = build_model(BACKBONE, method, weights_path=weights, random_init=tiny).to(dev).train()
            set_grad_checkpointing(m, True)
            randomise_lora_b(m)
            x = torch.randn(2, 3, 224, 224, device=dev)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                logits = m(x)
            assert logits.shape == (2, 20) and logits.dtype == torch.float32
            logits.square().mean().backward()
            for n, p in m.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), n
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else float("nan")
            print(f"ok fp16 fwd/bwd {method}: batch 2, checkpointing on, peak GPU {peak:.2f} GiB")
            del m, logits
            if dev == "cuda":
                torch.cuda.empty_cache()


def test_real_weights_sane(weights, dev):
    """Real pretrained weights: finite, non-degenerate pooled features (frozen model, batch 2)."""
    m = build_model(BACKBONE, "frozen", weights_path=weights).to(dev).eval()
    with torch.no_grad():
        f1 = m.forward_features(torch.randn(2, 3, 224, 224, device=dev))
        f2 = m.forward_features(torch.randn(2, 3, 224, 224, device=dev))
    assert f1.shape == (2, 1024) and torch.isfinite(f1).all() and torch.isfinite(f2).all()
    assert f1.std() > 1e-3 and (f1 - f2).abs().max() > 1e-3, "features look constant"
    print(f"ok real weights: features finite, mean {f1.mean():.3f} std {f1.std():.3f}")
    del m


def test_param_groups_and_roundtrip(weights, tiny):
    ctx = tiny_encoders() if tiny else contextlib.nullcontext()
    with ctx, tempfile.TemporaryDirectory() as d:
        for method in ("lora", "dora", "frozen"):
            torch.manual_seed(7)  # random-init encoders must match between a and b
            a = build_model(BACKBONE, method, weights_path=weights, random_init=tiny)
            groups = param_groups(a, 1e-3, 5e-4, 0.05)
            names = {g["name"]: g for g in groups}
            assert names["head_decay"]["lr"] == 1e-3 and names["head_decay"]["weight_decay"] == 0.05
            assert names["head_no_decay"]["weight_decay"] == 0.0
            if method != "frozen":
                assert names["adapter_decay"]["lr"] == 5e-4
            if method == "dora":
                assert names["adapter_no_decay"]["params"], "DoRA magnitudes must be in the no-decay group"
            with torch.no_grad():
                for p in a.parameters():
                    if p.requires_grad:
                        p.add_(0.01 * torch.randn_like(p))
            path = os.path.join(d, f"{method}.pt")
            save_trainable(a, path)
            torch.manual_seed(7)
            b = build_model(BACKBONE, method, weights_path=weights, random_init=tiny)
            a.eval(); b.eval()
            x = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                before = (a(x) - b(x)).abs().max().item()
                load_trainable(b, path)
                after = (a(x) - b(x)).abs().max().item()
            n_saved = len(torch.load(path, weights_only=True)["state"])
            n_train = sum(p.requires_grad for p in a.parameters())
            assert n_saved == n_train, (n_saved, n_train)
            assert before > 0 and after < 1e-6, (before, after)
            print(f"ok save/load {method}: {n_saved} tensors, {os.path.getsize(path) / 2 ** 20:.1f} MiB, "
                  f"output diff {before:.2e} -> {after:.1e}")
            del a, b
        bad = build_model(BACKBONE, "lora", weights_path=weights, random_init=tiny)
        try:
            load_trainable(bad, os.path.join(d, "dora.pt"))
            raise AssertionError("method mismatch should raise")
        except ValueError:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="RETFound checkpoint for the full ViT-L tests")
    ap.add_argument("--backbone", default="retfound", choices=["retfound", "vit_l_mae_in1k"],
                    help="ViT-L backbone to test; vit_l_mae_in1k downloads timm's MAE ImageNet-1k weights")
    ap.add_argument("--tiny", action="store_true", help="use ViT-Tiny and random init (CPU logic check)")
    a = ap.parse_args()
    BACKBONE = a.backbone
    if not a.tiny and a.backbone == "retfound" and a.weights is None:
        ap.error("pass --weights PATH for retfound, or use --tiny / --backbone vit_l_mae_in1k")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}, tiny={a.tiny}")
    test_heads()
    if a.backbone == "retfound":
        test_loader_checks()
    test_counts_and_split(a.weights, a.tiny)
    test_checkpointing_equivalence(a.weights, a.tiny, dev)
    test_fp16_fwd_bwd(a.weights, a.tiny, dev)
    if not a.tiny:
        test_real_weights_sane(a.weights, dev)
    test_param_groups_and_roundtrip(a.weights, a.tiny)
    print("ALL TESTS PASSED")
