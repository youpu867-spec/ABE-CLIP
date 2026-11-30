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


def iter_batches(iterable, n):
    it = iter(iterable)
    while True:
        chunk = list(islice(it, n))
        if not chunk:
            break
        yield chunk


def global_z_score(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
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


def compute_weighted_patch_similarity(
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


def compute_binding_consistency_score(
    matcher,
    prompt: str,
    valid_mask: torch.Tensor,
    refined_token_features: torch.Tensor,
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
    num_valid_tokens = refined_token_features.size(0)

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
        if max(attr_compact) >= num_valid_tokens or max(obj_compact) >= num_valid_tokens:
            continue

        refined_attribute = refined_token_features[attr_compact].mean(dim=0)
        refined_object = refined_token_features[obj_compact].mean(dim=0)

        refined_attribute = F.normalize(refined_attribute, p=2, dim=0)
        refined_object = F.normalize(refined_object, p=2, dim=0)

        attribute_patch_indices, attribute_patch_scores = topk_patch_indices_and_scores(refined_attribute, patch_feats, bind_patch_k)
        object_patch_indices, object_patch_scores = topk_patch_indices_and_scores(refined_object, patch_feats, bind_patch_k)

        pair_score = compute_weighted_patch_similarity(
            patch_feats=patch_feats,
            idx_a=attribute_patch_indices,
            score_a=attribute_patch_scores,
            idx_o=object_patch_indices,
            score_o=object_patch_scores,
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
        help="number of neighbor objects used for semantic refinement",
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
        help="top-K patches per refined attribute/object representation for binding consistency",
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
        help="weight of normalized binding consistency in the combined local score",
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

    for batch_idxs in iter_batches(list(range(len(image_names))), args.img_batch_size):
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
    original_alignment_scores = torch.zeros(n, 2)
    refined_alignment_scores = torch.zeros(n, 2)
    binding_consistency_scores = torch.zeros(n, 2)

    for _, img_batch in enumerate(
        tqdm(iter_batches(list(enumerate(image_names)), args.img_batch_size), desc="Images", unit="batch")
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

            original_caption_scores, refined_caption_scores, binding_caption_scores = [], [], []
            valid_patches = patch[bi]

            for cap in caps:
                cap = check_prompt(cap)

                # Original token features
                original_token_features, eot_index, valid_mask, _ = matcher.get_prompt_embeds_with_eid(cap)
                token_feats = matcher.model.text_filip_projection(original_token_features.squeeze(0))
                token_feats = F.normalize(token_feats, p=2, dim=-1)
                valid_token_feats = token_feats[valid_mask]

                sims = valid_token_feats @ valid_patches.T
                topk = sims.topk(args.top_k, dim=-1).values
                score = topk.mean()
                original_caption_scores.append(score)

                # Refined token features
                refined_token_features, _, _ = matcher.get_magnet_direction(
                    cap,
                    return_original=True,
                    K=args.neighbor_k,
                    lambda_pos=lambda_pos,
                    lambda_neg=lambda_neg,
                    neighbor_replace_ratio=args.neighbor_replace_ratio,
                    neighbor_replace_seed=args.neighbor_replace_seed,
                )

                refined_token_features = matcher.model.text_filip_projection(refined_token_features.squeeze(0))
                refined_token_features = F.normalize(refined_token_features, p=2, dim=-1)
                valid_refined_features = refined_token_features[valid_mask]

                refined_patch_similarities = valid_refined_features @ valid_patches.T
                refined_topk_scores = refined_patch_similarities.topk(args.top_k, dim=-1).values
                refined_alignment_score = refined_topk_scores.mean()
                refined_caption_scores.append(refined_alignment_score)

                # Attribute-object binding consistency
                binding_consistency_score = compute_binding_consistency_score(
                    matcher=matcher,
                    prompt=cap,
                    valid_mask=valid_mask,
                    refined_token_features=valid_refined_features,
                    patch_feats=valid_patches,
                    bind_patch_k=args.bind_patch_k,
                    attr_tau=args.attr_tau,
                    obj_tau=args.obj_tau,
                )
                binding_caption_scores.append(binding_consistency_score)

            original_alignment_scores[global_idx, 0] = original_caption_scores[0].detach().cpu()
            original_alignment_scores[global_idx, 1] = original_caption_scores[1].detach().cpu()
            refined_alignment_scores[global_idx, 0] = refined_caption_scores[0].detach().cpu()
            refined_alignment_scores[global_idx, 1] = refined_caption_scores[1].detach().cpu()
            binding_consistency_scores[global_idx, 0] = binding_caption_scores[0].detach().cpu()
            binding_consistency_scores[global_idx, 1] = binding_caption_scores[1].detach().cpu()

    # Global z-score on raw scores
    normalized_alignment_scores = global_z_score(refined_alignment_scores)
    normalized_binding_scores = global_z_score(binding_consistency_scores)

    # Local score after global z-score
    local_scores = normalized_alignment_scores + args.lambda_delta * normalized_binding_scores

    # strict only
    original_alignment_margin = (original_alignment_scores[:, 0] - original_alignment_scores[:, 1]).detach().cpu()
    refined_alignment_margin = (refined_alignment_scores[:, 0] - refined_alignment_scores[:, 1]).detach().cpu()
    binding_consistency_margin = (binding_consistency_scores[:, 0] - binding_consistency_scores[:, 1]).detach().cpu()
    local_margin = (local_scores[:, 0] - local_scores[:, 1]).detach().cpu()
    global_margin = (global_scores[:, 0] - global_scores[:, 1]).detach().cpu()

    original_alignment_accuracy = (original_alignment_margin > 0).float().mean().item()
    refined_alignment_accuracy = (refined_alignment_margin > 0).float().mean().item()
    binding_consistency_accuracy = (binding_consistency_margin > 0).float().mean().item()
    local_accuracy = (local_margin > 0).float().mean().item()
    global_accuracy = (global_margin > 0).float().mean().item()

    print(f"Strict original token-patch accuracy: {original_alignment_accuracy*100:.2f}%")
    print(f"Strict refined token-patch accuracy:  {refined_alignment_accuracy*100:.2f}%")
    print(f"Strict binding consistency accuracy:  {binding_consistency_accuracy*100:.2f}%")
    print(f"Strict combined local accuracy:       {local_accuracy*100:.2f}%")
    print(f"Strict global baseline accuracy:      {global_accuracy*100:.2f}%\n")

    # Binding consistency statistics
    binding_true_scores = binding_consistency_scores[:, 0].numpy()
    binding_false_scores = binding_consistency_scores[:, 1].numpy()
    binding_score_margin = binding_true_scores - binding_false_scores

    print("===== Binding consistency statistics =====")
    print(f"[true captions ] mean={binding_true_scores.mean():.6f}")
    print(f"[false captions] mean={binding_false_scores.mean():.6f}")
    print(
        f"[compare       ] true>false: {(binding_score_margin > 0).sum()} "
        f"({(binding_score_margin > 0).mean()*100:.2f}%) | "
        f"true=false: {(binding_score_margin == 0).sum()} "
        f"({(binding_score_margin == 0).mean()*100:.2f}%) | "
        f"true<false: {(binding_score_margin < 0).sum()} "
        f"({(binding_score_margin < 0).mean()*100:.2f}%)"
    )
    print(f"[margin        ] mean(true-false)={binding_score_margin.mean():.6f}")
    print(f"[margin abs    ] mean(|true-false|)={np.abs(binding_score_margin).mean():.6f}\n")

    # Global z-score summary
    print("===== Global z-score summary =====")
    print(f"[Refined alignment] mean={refined_alignment_scores.mean().item():.6f}, std={refined_alignment_scores.std().item():.6f}")
    print(f"[Binding consistency] mean={binding_consistency_scores.mean().item():.6f}, std={binding_consistency_scores.std().item():.6f}\n")

    # Binding consistency weight sweep
    print("=== Binding weight sweep: local = normalized alignment + weight * normalized binding consistency ===")
    binding_weights = torch.linspace(0, 2, 41)
    best_binding_weight = 0.0
    best_local_accuracy = 0.0
    line = []
    for binding_weight in binding_weights:
        combined_local_scores = normalized_alignment_scores + binding_weight * normalized_binding_scores
        combined_local_margin = (combined_local_scores[:, 0] - combined_local_scores[:, 1]).detach().cpu()
        acc = (combined_local_margin > 0).float().mean().item()
        line.append(f"binding_weight={float(binding_weight):.2f}  acc={acc*100:.2f}%")
        if acc > best_local_accuracy:
            best_local_accuracy = acc
            best_binding_weight = float(binding_weight)
    print(" ".join(line))
    print(f"[Binding weight] best weight={best_binding_weight:.2f}, acc≈{best_local_accuracy*100:.2f}%\n")

    # Global-local margin fusion
    eps = 1e-6
    fusion_weights = torch.linspace(0, 1, 101)

    print("=== Global-local fusion: weighted sum of scaled margins; threshold 0 ===")
    global_margin_std = global_margin.std() + eps
    local_margin_std = local_margin.std() + eps
    best_fusion_weight, best_fusion_accuracy = 0.0, 0.0
    line = []
    for fusion_weight in fusion_weights:
        fused_margin = fusion_weight * (global_margin / global_margin_std) + (1 - fusion_weight) * (local_margin / local_margin_std)
        acc = (fused_margin > 0).float().mean().item()
        line.append(f"fusion_weight={float(fusion_weight):.2f}  acc={acc*100:.2f}%")
        if acc > best_fusion_accuracy:
            best_fusion_weight, best_fusion_accuracy = float(fusion_weight), acc
    print(" ".join(line))
    print(f"[Global-local fusion] best weight={best_fusion_weight:.2f}, acc≈{best_fusion_accuracy*100:.2f}%\n")


if __name__ == "__main__":
    main()
