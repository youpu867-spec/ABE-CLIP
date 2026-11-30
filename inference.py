#!/usr/bin/env python

import argparse
import json
import torch
import stanza
from pathlib import Path
from itertools import islice
from tqdm import tqdm
from PIL import Image
import numpy as np
import torch.nn.functional as F

from abe import ClipPatchTokenMatcher
from utils import check_prompt, get_pairs

np.set_printoptions(threshold=np.inf)



def load_pairs(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for item in data:
        yield item["image_path"], item["true_caption"], item["false_caption"]


def grouper(iterable, n):
    it = iter(iterable)
    while True:
        chunk = list(islice(it, n))
        if not chunk:
            break
        yield chunk

def global_z(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mu = x.mean()
    sd = x.std()
    return (x - mu) / (sd + eps)


def build_valid_index_map(valid_mask: torch.Tensor):
    valid_positions = torch.nonzero(valid_mask, as_tuple=True)[0].tolist()
    return {orig_idx: compact_idx for compact_idx, orig_idx in enumerate(valid_positions)}


def topk_patch_indices_and_scores(token_vec: torch.Tensor, patch_feats: torch.Tensor, top_k: int):
    """
    token_vec: [D]
    patch_feats: [P, D], normalized
    return:
      idx  : top-k patch indices
      vals : token->patch cosine similarity on those indices
    """
    sims = token_vec @ patch_feats.T  # [P]
    k = min(top_k, sims.numel())
    vals, idx = sims.topk(k, dim=-1)
    return idx, vals


def patch_set_similarity_weighted_average(
    patch_feats: torch.Tensor,
    idx_a: torch.Tensor,
    score_a: torch.Tensor,
    idx_o: torch.Tensor,
    score_o: torch.Tensor,
    attr_tau: float = 0.1,
    obj_tau: float = 0.1,
):
    if idx_a.numel() == 0 or idx_o.numel() == 0:
        return torch.tensor(0.0, device=patch_feats.device, dtype=patch_feats.dtype)

    tau_a = max(float(attr_tau), 1e-6)
    tau_o = max(float(obj_tau), 1e-6)

    w_a = F.softmax(score_a / tau_a, dim=0)   # [Ka]
    w_o = F.softmax(score_o / tau_o, dim=0)   # [Ko]

    pa = patch_feats[idx_a]   # [Ka, D]
    po = patch_feats[idx_o]   # [Ko, D]
    sim = pa @ po.T           # [Ka, Ko]

    weight_mat = w_a.unsqueeze(1) * w_o.unsqueeze(0)  # [Ka, Ko]
    return torch.sum(weight_mat * sim)


def compute_formula9_weighted_score_with_matcher(
    matcher,
    prompt: str,
    valid_mask: torch.Tensor,
    post_valid_token_feats: torch.Tensor,
    patch_feats: torch.Tensor,
    bind_patch_k: int = 5,
    attr_tau: float = 0.1,
    obj_tau: float = 0.1,
):
    text_inds = matcher.tokenizer(
        prompt,
        truncation=True,
        max_length=matcher.tokenizer.model_max_length,
        add_special_tokens=True
    )["input_ids"]

    pairs = get_pairs(prompt, matcher.parser)
    valid_index_map = build_valid_index_map(valid_mask)

    scores = []
    t_post = post_valid_token_feats.size(0)

    for pair in pairs:
        if pair["concept"] == pair["subject"]:
            continue

        attr_indices, obj_indices = matcher.get_attribute_object_indices(prompt, pair, text_inds)

        if attr_indices is None or obj_indices is None:
            continue
        if len(attr_indices) == 0 or len(obj_indices) == 0:
            continue

        attr_compact = [valid_index_map[i] for i in attr_indices if i in valid_index_map]
        obj_compact = [valid_index_map[i] for i in obj_indices if i in valid_index_map]

        if len(attr_compact) == 0 or len(obj_compact) == 0:
            continue
        if max(attr_compact) >= t_post or max(obj_compact) >= t_post:
            continue

        attr_post = post_valid_token_feats[attr_compact].mean(dim=0)
        obj_post = post_valid_token_feats[obj_compact].mean(dim=0)

        attr_post = F.normalize(attr_post, p=2, dim=0)
        obj_post = F.normalize(obj_post, p=2, dim=0)

        idx_attr_post, score_attr_post = topk_patch_indices_and_scores(attr_post, patch_feats, bind_patch_k)
        idx_obj_post, score_obj_post = topk_patch_indices_and_scores(obj_post, patch_feats, bind_patch_k)

        pair_score = patch_set_similarity_weighted_average(
            patch_feats=patch_feats,
            idx_a=idx_attr_post,
            score_a=score_attr_post,
            idx_o=idx_obj_post,
            score_o=score_obj_post,
            attr_tau=attr_tau,
            obj_tau=obj_tau,
        )
        scores.append(pair_score)

    if len(scores) == 0:
        return torch.tensor(0.0, device=patch_feats.device, dtype=patch_feats.dtype)

    return torch.stack(scores).mean()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--text_json_path", type=Path, required=True)
    parser.add_argument("--candidates_txt", type=Path, required=True)
    parser.add_argument("--candidate_embeds", type=Path, required=True)

    parser.add_argument(
        "--neighbor_k", type=int, default=5,
        help="number of neighbor objects used in get_magnet_direction",
    )

    parser.add_argument("--model", type=Path, default="C:/fg-clip-base")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img_batch_size", type=int, default=32)
    parser.add_argument("--cap_batch_size", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=5)

    parser.add_argument(
        "--lambda_pos", type=float, required=True,
        help="positive binding coefficient in t'_k = t_k + lambda_pos*b_k^+ - lambda_neg*b_k^-",
    )
    parser.add_argument(
        "--lambda_neg", type=float, required=True,
        help="negative binding coefficient in t'_k = t_k + lambda_pos*b_k^+ - lambda_neg*b_k^-",
    )

    parser.add_argument(
        "--bind_patch_k", type=int, default=5,
        help="top-K patches used by refined attribute/object tokens in Formula (9)",
    )
    parser.add_argument(
        "--attr_tau", type=float, default=0.1,
        help="softmax temperature for attribute patch weights",
    )
    parser.add_argument(
        "--obj_tau", type=float, default=0.1,
        help="softmax temperature for object patch weights",
    )

    parser.add_argument(
        "--lambda_delta", type=float, default=1.0,
        help="coefficient for z-scored Formula(9) in S_local = z(S_mag) + lambda_delta * z(Delta)",
    )

    parser.add_argument(
        "--neighbor_replace_ratio", type=float, default=0.0,
        help="randomly replace this fraction of selected neighbors, e.g. 0.0/0.25/0.5/0.75/1.0",
    )
    parser.add_argument(
        "--neighbor_replace_seed", type=int, default=42,
        help="random seed for neighbor replacement",
    )

    parser.add_argument(
        "--vocab_keep_ratio", type=float, default=1.0,
        help="randomly keep this fraction of the original candidate vocab, e.g. 1.0/0.75/0.5/0.25",
    )
    parser.add_argument(
        "--vocab_keep_seed", type=int, default=42,
        help="random seed for vocab pruning",
    )

    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    lambda_pos = float(args.lambda_pos)
    lambda_neg = float(args.lambda_neg)

    nlp = stanza.Pipeline(lang='en', processors='tokenize,pos,constituency', download_method=None)
    matcher = ClipPatchTokenMatcher(
        model_root=args.model,
        device=args.device,
        candidate_txt=str(args.candidates_txt),
        candidate_embs_pt=str(args.candidate_embeds),
        parser=nlp,
    )

    with open(args.candidates_txt, "r", encoding="utf-8") as f:
        matcher.candidates = [l.strip() for l in f if l.strip()]
    matcher.candidate_embs = torch.load(str(args.candidate_embeds), map_location=args.device).squeeze(0)

    matcher.random_prune_candidate_vocab(
        keep_ratio=args.vocab_keep_ratio,
        seed=args.vocab_keep_seed
    )

    pairs = list(load_pairs(args.text_json_path))

    n = len(pairs)
    print(
        f"Total {n} image-caption pairs loaded from {args.text_json_path}\n"
        f"[lambda_pos={lambda_pos}, lambda_neg={lambda_neg}, "
        f"neighbor_k={args.neighbor_k}, bind_patch_k={args.bind_patch_k}, "
        f"attr_tau={args.attr_tau}, obj_tau={args.obj_tau}, "
        f"lambda_delta={args.lambda_delta}, "
        f"neighbor_replace_ratio={args.neighbor_replace_ratio}, "
        f"neighbor_replace_seed={args.neighbor_replace_seed}, "
        f"vocab_keep_ratio={args.vocab_keep_ratio}, "
        f"vocab_keep_seed={args.vocab_keep_seed}, "
        f"pruned_vocab_size={len(matcher.candidates)}]"
    )

    image_names = [p[0] for p in pairs]
    true_captions = [p[1] for p in pairs]
    false_captions = [p[2] for p in pairs]

    # Baseline: global FG-CLIP embed
    tokenizer = matcher.tokenizer
    correct = 0

    global_scores = torch.zeros(n, 2)
    filled = torch.zeros(n, dtype=torch.bool)

    for batch_idxs in grouper(list(range(len(image_names))), args.img_batch_size):
        imgs = torch.cat([
            matcher.image_processor(
                images=Image.open(args.image_dir / image_names[i]).convert("RGB"),
                return_tensors="pt"
            ).pixel_values
            for i in batch_idxs
        ], dim=0).to(args.device)

        with torch.no_grad():
            img_embs = matcher.model.get_image_features(pixel_values=imgs)
            if isinstance(img_embs, tuple):
                img_embs = img_embs[0]
            img_embs = F.normalize(img_embs, p=2, dim=-1)

        bsz, d = img_embs.shape

        flat_texts = []
        for i in batch_idxs:
            flat_texts += [true_captions[i], false_captions[i]]

        enc = tokenizer(flat_texts, padding=True, return_tensors="pt").to(args.device)
        with torch.no_grad():
            text_embs = matcher.model.get_text_features(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask
            )
            if isinstance(text_embs, tuple):
                text_embs = text_embs[0]
            text_embs = F.normalize(text_embs, p=2, dim=-1)

        text_embs = text_embs.view(bsz, 2, d)
        sims = (img_embs.unsqueeze(1) * text_embs).sum(dim=-1)

        for j, idx in enumerate(batch_idxs):
            global_scores[idx] = sims[j].detach().cpu()
            filled[idx] = True

        correct += (sims.argmax(dim=-1) == 0).sum().item()

    baseline_acc = correct / len(image_names)
    assert filled.all(), f"Some indices of global_scores were never written: {torch.where(~filled)[0][:10].tolist()}"

    # Token↔Patch
    score_matrix_eid = torch.zeros(n, 2)
    score_matrix_mag = torch.zeros(n, 2)
    score_matrix_formula9 = torch.zeros(n, 2)

    for _, img_batch in enumerate(
        tqdm(grouper(list(enumerate(image_names)), args.img_batch_size), desc="Images", unit="batch")
    ):
        batch_idxs, batch_fns = zip(*img_batch)

        imgs = torch.cat([
            matcher.image_processor(
                images=Image.open(args.image_dir / fn).convert("RGB"),
                return_tensors="pt"
            ).pixel_values
            for fn in batch_fns
        ], dim=0).to(args.device)

        with torch.no_grad():
            patch = matcher.model.get_image_dense_features(
                pixel_values=imgs,
                output_attentions=False,
                output_hidden_states=False,
                interpolate_pos_encoding=False
            )
            if isinstance(patch, tuple):
                patch = patch[0]
            patch = F.normalize(patch, p=2, dim=-1, eps=1e-6)

        for bi, global_idx in enumerate(batch_idxs):
            caps = [true_captions[global_idx], false_captions[global_idx]]

            feats_eid, feats_mag, feats_formula9 = [], [], []
            valid_patches = patch[bi]

            for cap in caps:
                cap = check_prompt(cap)

                # EID tokens
                eid_feats, eot_index, valid_mask, _ = matcher.get_prompt_embeds_with_eid(cap)
                token_feats = matcher.model.text_filip_projection(eid_feats.squeeze(0))
                token_feats = F.normalize(token_feats, p=2, dim=-1)
                valid_token_feats = token_feats[valid_mask]

                sims = valid_token_feats @ valid_patches.T
                topk = sims.topk(args.top_k, dim=-1).values
                score = topk.mean()
                feats_eid.append(score)

                # MAG tokens
                mag_feats, _, _ = matcher.get_magnet_direction(
                    cap,
                    return_original=True,
                    K=args.neighbor_k,
                    lambda_pos=lambda_pos,
                    lambda_neg=lambda_neg,
                    neighbor_replace_ratio=args.neighbor_replace_ratio,
                    neighbor_replace_seed=args.neighbor_replace_seed,
                )

                mag_feats = matcher.model.text_filip_projection(mag_feats.squeeze(0))
                mag_feats = F.normalize(mag_feats, p=2, dim=-1)
                valid_mag_feats = mag_feats[valid_mask]

                sims_mag = valid_mag_feats @ valid_patches.T
                topk_mag = sims_mag.topk(args.top_k, dim=-1).values
                score_mag = topk_mag.mean()
                feats_mag.append(score_mag)

                # Formula (9): weighted average patch-set similarity
                formula9_score = compute_formula9_weighted_score_with_matcher(
                    matcher=matcher,
                    prompt=cap,
                    valid_mask=valid_mask,
                    post_valid_token_feats=valid_mag_feats,
                    patch_feats=valid_patches,
                    bind_patch_k=args.bind_patch_k,
                    attr_tau=args.attr_tau,
                    obj_tau=args.obj_tau,
                )
                feats_formula9.append(formula9_score)

            score_matrix_eid[global_idx, 0] = feats_eid[0].detach().cpu()
            score_matrix_eid[global_idx, 1] = feats_eid[1].detach().cpu()
            score_matrix_mag[global_idx, 0] = feats_mag[0].detach().cpu()
            score_matrix_mag[global_idx, 1] = feats_mag[1].detach().cpu()
            score_matrix_formula9[global_idx, 0] = feats_formula9[0].detach().cpu()
            score_matrix_formula9[global_idx, 1] = feats_formula9[1].detach().cpu()

    # Global z-score on raw scores
    score_matrix_mag_z = global_z(score_matrix_mag)
    score_matrix_formula9_z = global_z(score_matrix_formula9)

    # Local score after global z-score
    score_matrix_local = score_matrix_mag_z + args.lambda_delta * score_matrix_formula9_z

    # strict only
    de = (score_matrix_eid[:, 0] - score_matrix_eid[:, 1]).detach().cpu()
    dm = (score_matrix_mag[:, 0] - score_matrix_mag[:, 1]).detach().cpu()
    df9 = (score_matrix_formula9[:, 0] - score_matrix_formula9[:, 1]).detach().cpu()
    dl = (score_matrix_local[:, 0] - score_matrix_local[:, 1]).detach().cpu()
    dg = (global_scores[:, 0] - global_scores[:, 1]).detach().cpu()

    acc_eid_strict = (de > 0).float().mean().item()
    acc_mag_strict = (dm > 0).float().mean().item()
    acc_formula9_strict = (df9 > 0).float().mean().item()
    acc_local_strict = (dl > 0).float().mean().item()
    baseline_acc_strict = (dg > 0).float().mean().item()

    print(f"strict Orig FGCLIP token↔patch true>false acc: {acc_eid_strict*100:.2f}%")
    print(f"strict Magnet token↔patch true>false acc:      {acc_mag_strict*100:.2f}%")
    print(f"strict Formula-9 weighted acc:                 {acc_formula9_strict*100:.2f}%")
    print(f"strict Local score acc:                        {acc_local_strict*100:.2f}%")
    print(f"strict Baseline global acc:                    {baseline_acc_strict*100:.2f}%\n")

    # Formula (9) statistics
    f9_true = score_matrix_formula9[:, 0].numpy()
    f9_false = score_matrix_formula9[:, 1].numpy()
    f9_margin = f9_true - f9_false

    print("===== Formula-9 weighted statistics =====")
    print(f"[true captions ] mean={f9_true.mean():.6f}")
    print(f"[false captions] mean={f9_false.mean():.6f}")
    print(
        f"[compare       ] true>false: {(f9_margin > 0).sum()} "
        f"({(f9_margin > 0).mean()*100:.2f}%) | "
        f"true=false: {(f9_margin == 0).sum()} "
        f"({(f9_margin == 0).mean()*100:.2f}%) | "
        f"true<false: {(f9_margin < 0).sum()} "
        f"({(f9_margin < 0).mean()*100:.2f}%)"
    )
    print(f"[margin        ] mean(true-false)={f9_margin.mean():.6f}")
    print(f"[margin abs    ] mean(|true-false|)={np.abs(f9_margin).mean():.6f}\n")

    # Global z-score summary
    print("===== Global z-score summary =====")
    print(f"[S_mag     ] mean={score_matrix_mag.mean().item():.6f}, std={score_matrix_mag.std().item():.6f}")
    print(f"[Formula-9 ] mean={score_matrix_formula9.mean().item():.6f}, std={score_matrix_formula9.std().item():.6f}\n")

    # lambda_delta sweep on z-scored local
    print("=== Lambda-delta sweep after global z-score: S_local = z(S_mag) + lambda * z(Formula9) ===")
    lambdas = torch.linspace(0, 2, 41)
    best_lam = 0.0
    best_acc = 0.0
    line = []
    for lam in lambdas:
        score_mat = score_matrix_mag_z + lam * score_matrix_formula9_z
        dlam = (score_mat[:, 0] - score_mat[:, 1]).detach().cpu()
        acc = (dlam > 0).float().mean().item()
        line.append(f"lambda={float(lam):.2f}  acc={acc*100:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_lam = float(lam)
    print(" ".join(line))
    print(f"[Lambda-delta] best lambda≈{best_lam:.2f}, acc≈{best_acc*100:.2f}%\n")

    # Fusion-1 only
    eps = 1e-6
    alphas = torch.linspace(0, 1, 101)

    print("=== [Fusion-1] scale-only margins: fused = a*dg/std_g + (1-a)*dl/std_l; threshold 0 ===")
    sd_g = dg.std() + eps
    sd_l = dl.std() + eps
    best_a1, best_acc1 = 0.0, 0.0
    line = []
    for a in alphas:
        fused = a * (dg / sd_g) + (1 - a) * (dl / sd_l)
        acc = (fused > 0).float().mean().item()
        line.append(f"alpha={float(a):.2f}  acc={acc*100:.2f}%")
        if acc > best_acc1:
            best_a1, best_acc1 = float(a), acc
    print(" ".join(line))
    print(f"[Fusion-1] best alpha≈{best_a1:.2f}, acc≈{best_acc1*100:.2f}%\n")


if __name__ == "__main__":
    main()
