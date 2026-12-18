"""Batched training for upstream test_probing.train_and_predict_with_probe (performance only).

Upstream trains every (hidden size, layer) MLP probe one after another: ~50 s per layer on an
A100, ~5 h per in-dataset job, ~700 job-hours for 8 models.  Here all per-layer probes of one
hidden size train together as a stacked MLP (and the all-layers probe as a stack of one), with:
  * identical data, splits and label processing (code mirrors upstream lines 31-80),
  * identical initial weights: upstream re-seeds per call (torch.manual_seed(seed)), builds
    Linear(D,h)-ReLU-Linear(h,out)[-Softmax] on the CPU, moves it to CUDA and applies xavier init;
    the same sequence is replayed once and copied to every probe,
  * identical shuffles: one torch.randperm(N) per epoch on the CPU generator, as upstream does
    inside every call after the same seeding,
  * AdamW(lr=1e-4) (elementwise, so stacking is equivalent), batch size, epochs, CE on the
    softmax output for classification / MSE for regression, per-probe early stopping
    (patience 40, min_delta 1e-6 on val accuracy / val MSE), best-validation state kept,
  * one deviation: fp32 parameters/optimizer with TF32 matmuls (ERP_FAST_TF32=1, default) instead of
    upstream's fp16 autocast + GradScaler.
The trained state of each layer is then passed back to upstream's own function as
`best_model_state`, so prediction, scoring, saving and result files are upstream's code.
"""
from __future__ import annotations

import collections
import contextlib
import fcntl
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler

LOG = lambda m: print(f"[fast_probe] {m}", file=sys.stderr, flush=True)


def _labels(args, y_train, y_val, y_test, task_type, all_train_labels):
    keep_tr = keep_va = None
    same = args.train_dataset_name == args.test_dataset_name and args.process_step == -1
    if task_type == "classification":
        y_train, y_val, y_test = y_train.astype(int), y_val.astype(int), y_test.astype(int)
        if "commonsense" in args.train_dataset_name:
            keep_tr, keep_va = y_train < 3, y_val < 3
            y_train, y_val, y_test = y_train[keep_tr], y_val[keep_va], y_test[y_test < 3]
        le = LabelEncoder()
        le.fit(np.concatenate([y_train, y_val, y_test]) if same else y_train)
        le.classes_ = np.append(le.classes_, max(le.classes_) + 1)
        ytr = torch.as_tensor(le.transform(y_train)).long()
        yva = torch.as_tensor(le.transform(y_val)).long()
        out = len(le.classes_)
    else:
        sc = StandardScaler()
        y_all = np.concatenate([y_train, y_val, y_test]) if same else all_train_labels
        y_ = sc.fit_transform(y_all.reshape(-1, 1))
        ytr = torch.Tensor(y_[: len(y_train)]).reshape(-1, 1)
        yva = torch.Tensor(y_[len(y_train): len(y_train) + len(y_val)]).reshape(-1, 1)
        out = 1
    return ytr, yva, keep_tr, keep_va, out


def _init_state(D, h, out, task_type, seed):
    torch.manual_seed(seed)
    layers = [torch.nn.Linear(D, h), torch.nn.ReLU(), torch.nn.Linear(h, out)]
    if task_type == "classification":
        layers.append(torch.nn.Softmax(dim=1))
    m = torch.nn.Sequential(*layers).to(torch.device("cuda"))

    def init_weights(mod):
        if isinstance(mod, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                torch.nn.init.zeros_(mod.bias)

    m.apply(init_weights)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def _train_stack(get_x, n_tr, xva_get, n_va, ytr, yva, P, D, h, out, task_type, args, seed):
    """get_x(idx)->[P,B,D] fp32; xva_get(sl)->[P,b,D] fp32."""
    init = _init_state(D, h, out, task_type, seed)
    # TF32 tensor-core matmuls for training (10-bit mantissa, as upstream's fp16 autocast); restored after
    tf32 = os.environ.get("ERP_FAST_TF32", "1") == "1"
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        return _train_loop(init, get_x, n_tr, xva_get, n_va, ytr, yva, P, task_type, args)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _train_loop(init, get_x, n_tr, xva_get, n_va, ytr, yva, P, task_type, args):
    W1 = init["0.weight"][None].repeat(P, 1, 1).requires_grad_()
    b1 = init["0.bias"][None].repeat(P, 1).requires_grad_()
    W2 = init["2.weight"][None].repeat(P, 1, 1).requires_grad_()
    b2 = init["2.bias"][None].repeat(P, 1).requires_grad_()
    params = [W1, b1, W2, b2]
    best = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=1e-4)
    cls = task_type == "classification"

    def fwd(x):
        hd = torch.relu(torch.baddbmm(b1[:, None], x, W1.transpose(1, 2)))
        o = torch.baddbmm(b2[:, None], hd, W2.transpose(1, 2))
        return torch.softmax(o, -1) if cls else o

    ytr_c, yva_c = ytr.cuda(), yva.cuda()
    best_val = torch.full((P,), 0.0 if cls else 1e6, device="cuda")
    counter = torch.zeros(P, dtype=torch.long, device="cuda")
    active = torch.ones(P, dtype=torch.bool, device="cuda")
    bs, t = args.batch_size, 0
    for t in range(args.n_epochs):
        perm = torch.randperm(n_tr).cuda()
        for j in range(0, n_tr, bs):
            idx = perm[j: j + bs]
            o = fwd(get_x(idx))
            yb = ytr_c[idx]
            if cls:
                B = o.shape[1]
                loss = F.cross_entropy(o.reshape(P * B, -1), yb.repeat(P), reduction="none").view(P, B).mean(1).sum()
            else:
                loss = ((o - yb[None]) ** 2).mean((1, 2)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            if cls:
                correct = torch.zeros(P, device="cuda")
                for s in range(0, n_va, 2048):
                    correct += (fwd(xva_get(slice(s, s + 2048))).argmax(-1) == yva_c[s: s + 2048][None]).float().sum(1)
                val = correct / n_va
                improved = val > best_val + 1e-6
            else:
                se = torch.zeros(P, device="cuda")
                for s in range(0, n_va, 2048):
                    se += ((fwd(xva_get(slice(s, s + 2048))) - yva_c[s: s + 2048][None]) ** 2).sum((1, 2))
                val = se / n_va
                improved = val < best_val - 1e-6
            improved &= active
            if improved.any():
                for b, p in zip(best, params):
                    b[improved] = p.detach()[improved]
                best_val = torch.where(improved, val, best_val)
            counter = torch.where(improved, torch.zeros_like(counter), counter + active.long())
            active &= counter < 40
            if not active.any():
                break
    # OrderedDict like nn.Module.state_dict() (upstream save_results only accepts that type)
    states = [collections.OrderedDict([("0.weight", best[0][p].clone()), ("0.bias", best[1][p].clone()),
                                       ("2.weight", best[2][p].clone()), ("2.bias", best[3][p].clone())]) for p in range(P)]
    return states, t + 1, best_val.tolist()


class _Fast:
    def __init__(self, orig):
        self.orig = orig
        self.key = None
        self.states = {}
        self.gpu = None
        verify = os.environ.get("ERP_FAST_PROBE_VERIFY", "")  # e.g. "16:0,8,16,31"
        self.verify = (int(verify.split(":")[0]), verify.split(":")[1].split(",")) if verify else None
        self.verify_rows = []

    def _gpu_data(self, x_train, x_val, keep_tr, keep_va):
        base_tr, base_va = x_train._base, x_val._base
        assert base_tr is not None and base_tr.dim() == 3 and base_tr.shape[0] == x_train.shape[0], "x_train is not a layer view"
        assert base_va is not None and base_va.dim() == 3 and base_va.shape[0] == x_val.shape[0], "x_val is not a layer view"
        if self.gpu is None or self.gpu[0] is not base_tr:
            xtr, xva = base_tr, base_va
            if keep_tr is not None:
                xtr, xva = xtr[torch.from_numpy(keep_tr)], xva[torch.from_numpy(keep_va)]
            self.gpu = (base_tr, xtr.cuda(), xva.cuda())
            LOG(f"features on GPU: train {tuple(xtr.shape)} val {tuple(xva.shape)} {xtr.dtype}")
        return self.gpu[1], self.gpu[2]

    def _big_call(self, *a):
        lock = os.path.join(os.environ.get("ERP_ROOT", "/root/erp"), "logs", ".gpu_big.lock")
        for attempt in range(30):
            with open(lock, "a") as fh, contextlib.ExitStack() as st:
                fcntl.flock(fh, fcntl.LOCK_EX)
                st.callback(fcntl.flock, fh, fcntl.LOCK_UN)
                try:
                    return self.orig(*a)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    LOG(f"OOM in all_layers prediction, retry {attempt + 1} in 60s")
            time.sleep(60)
        raise RuntimeError("all_layers prediction: GPU still full after 30 retries")

    def __call__(self, args, best_model_state, x_train, y_train, x_val, y_val, x_test, y_test, task_type,
                 all_train_labels, layer_id, hidden_size, seed=0):
        if best_model_state:  # cross-dataset / loaded probe: upstream path (prediction only)
            if layer_id == "all_layers":
                self.gpu = None
                torch.cuda.empty_cache()
                return self._big_call(args, best_model_state, x_train, y_train, x_val, y_val, x_test, y_test,
                                      task_type, all_train_labels, layer_id, hidden_size, seed)
            return self.orig(args, best_model_state, x_train, y_train, x_val, y_val, x_test, y_test, task_type,
                             all_train_labels, layer_id, hidden_size, seed)
        group = "all" if layer_id == "all_layers" else "layers"
        key = (hidden_size, seed, group)
        if key != self.key:
            t0 = time.time()
            ytr, yva, keep_tr, keep_va, out = _labels(args, y_train, y_val, y_test, task_type, all_train_labels)
            Xtr, Xva = self._gpu_data(x_train, x_val, keep_tr, keep_va)
            N, L, H = Xtr.shape
            if group == "layers":
                P, D = L, H
                get_x = lambda idx: Xtr[idx].transpose(0, 1).float()
                xva_get = lambda sl: Xva[sl].transpose(0, 1).float()
            else:
                P, D = 1, L * H
                get_x = lambda idx: Xtr[idx].reshape(len(idx), -1).float()[None]
                xva_get = lambda sl: Xva[sl].reshape(Xva[sl].shape[0], -1).float()[None]
            states, ep, bv = _train_stack(get_x, N, xva_get, Xva.shape[0], ytr, yva, P, D, hidden_size, out, task_type, args, seed)
            names = [str(i) for i in range(L)] if group == "layers" else ["all_layers"]
            self.states = dict(zip(names, states))
            self.key = key
            torch.cuda.empty_cache()
            LOG(f"hidden {hidden_size} {group}: {P} probes, {ep} epochs, {time.time()-t0:.0f}s, best val {np.round(bv, 4).tolist()}")
        if layer_id == "all_layers":
            # upstream's prediction moves all layers' features to the GPU in fp32 (~4-10 GB): drop our
            # cache first, let one job at a time do it, and wait and retry if the GPU is still full
            self.gpu = None
            torch.cuda.empty_cache()
            res = self._big_call(args, self.states[layer_id], x_train, y_train, x_val, y_val, x_test, y_test,
                                 task_type, all_train_labels, layer_id, hidden_size, seed)
        else:
            res = self.orig(args, self.states[layer_id], x_train, y_train, x_val, y_val, x_test, y_test, task_type,
                            all_train_labels, layer_id, hidden_size, seed)
        if self.verify and hidden_size == self.verify[0] and layer_id in self.verify[1]:
            t0 = time.time()
            ref = self.orig(args, None, x_train, y_train, x_val, y_val, x_test, y_test, task_type,
                            all_train_labels, layer_id, hidden_size, seed)
            self.verify_rows.append((layer_id, res[-1], ref[-1]))
            LOG(f"VERIFY layer {layer_id} h{hidden_size}: fast {res[-1]} upstream {ref[-1]} ({time.time()-t0:.0f}s)")
            if len(self.verify_rows) == len(self.verify[1]):
                LOG("VERIFY done")
                raise SystemExit(0)
        return res


def wrap(orig):
    return _Fast(orig)
