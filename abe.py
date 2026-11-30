import torch
import numpy as np
import random
from transformers import AutoImageProcessor, AutoTokenizer, AutoModelForCausalLM
from utils import get_pairs, get_span, get_word_inds, check_prompt


class ClipPatchTokenMatcher:
    def __init__(
        self,
        model_root: str,
        device: str,
        candidate_txt: str,
        candidate_embs_pt: str,
        parser: object = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_root, trust_remote_code=True
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_root)
        self.image_processor = AutoImageProcessor.from_pretrained(model_root)

        # adapt the old .preprocess API
        self.preprocess = lambda img: self.image_processor.preprocess(
            img, return_tensors="pt"
        ).pixel_values.to(self.device)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        with open(candidate_txt, "r", encoding="utf-8") as f:
            self.candidates = [w.strip() for w in f if w.strip()]

        self.candidate_embs = torch.load(candidate_embs_pt, map_location=self.device).squeeze(0)
        assert len(self.candidates) == self.candidate_embs.shape[0]

        self.parser = parser

        # key: checked prompt string
        # value: (token_embs, eot_index, valid_mask, pooled)
        self.text_embed_cache = {}

        # key: (checked prompt string, tok_no, tok_num)
        # value: target eot token embedding
        self.eot_cache = {}

    def _clear_text_cache(self):
        self.text_embed_cache.clear()
        self.eot_cache.clear()

    @torch.no_grad()
    def random_prune_candidate_vocab(self, keep_ratio: float = 1.0, seed: int = 42):
        keep_ratio = float(keep_ratio)
        keep_ratio = max(0.0, min(1.0, keep_ratio))

        total = len(self.candidates)
        if total == 0:
            return

        keep_num = int(round(total * keep_ratio))
        keep_num = max(1, min(total, keep_num))

        if keep_num == total:
            return

        rng = np.random.RandomState(seed)
        keep_indices = rng.choice(total, size=keep_num, replace=False)
        keep_indices = np.sort(keep_indices)

        self.candidates = [self.candidates[i] for i in keep_indices.tolist()]
        self.candidate_embs = self.candidate_embs[
            torch.tensor(keep_indices, device=self.candidate_embs.device)
        ]

    @torch.no_grad()
    def get_prompt_embeds_with_eid(self, prompt: str):
        prompt = check_prompt(prompt)

        if prompt in self.text_embed_cache:
            token_embs, eot_index, valid_mask, pooled = self.text_embed_cache[prompt]
            return token_embs.clone(), eot_index, valid_mask.clone(), pooled.clone()

        # 1) tokenize
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
        ).to(self.device)

        input_ids = enc.input_ids              # [1, T]
        attention_mask = enc.attention_mask    # [1, T]

        # 2) position_ids
        seq_len = input_ids.shape[-1]
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)  # [1, T]

        # 3) text_model
        with torch.no_grad():
            outputs = self.model.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
                walk_short_pos="short",
            )

        token_embs = outputs.last_hidden_state    # [1, T, D]
        pooled = outputs.pooler_output            # [1, D_text]

        # 4) valid mask + EOT index
        valid_mask = attention_mask.bool().squeeze(0)   # [T]
        eos_id = self.tokenizer.eos_token_id
        eot_indices = (input_ids[0] == eos_id).nonzero(as_tuple=True)[0]
        eot_index = eot_indices[0].item() if len(eot_indices) > 0 else seq_len - 1

        self.text_embed_cache[prompt] = (
            token_embs.detach(),
            eot_index,
            valid_mask.detach(),
            pooled.detach(),
        )

        return token_embs, eot_index, valid_mask, pooled

    def get_attribute_object_indices(self, prompt: str, pair: dict, text_inds: list):
        try:
            concept_span = get_span(prompt, pair["concept"])
            subject_span = get_span(prompt, pair["subject"])
        except Exception:
            return None, None

        concept_indices = get_word_inds(
            prompt, concept_span, tokenizer=self.tokenizer, text_inds=text_inds
        )
        subject_indices = get_word_inds(
            prompt, subject_span, tokenizer=self.tokenizer, text_inds=text_inds
        )

        if not concept_indices or not subject_indices:
            return None, None

        subject_set = set(subject_indices)
        attribute_indices = [i for i in concept_indices if i not in subject_set]

        if len(attribute_indices) == 0:
            return None, subject_indices

        return attribute_indices, subject_indices

    @torch.no_grad()
    def get_magnet_direction(
        self,
        prompt,
        pairs=None,
        alphas=None,
        betas=None,
        K=5,
        alpha_lambda=0.6,
        use_neg=True,
        use_pos=True,
        neighbor="feature",
        return_original=False,
        lambda_pos=1.0,
        lambda_neg=1.0,
        neighbor_replace_ratio=0.0,
        neighbor_replace_seed=0,
    ):
        prompt = check_prompt(prompt)

        text_inds = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            add_special_tokens=True,
        )["input_ids"]

        self.eot_index = len(text_inds) - 1

        if pairs is None:
            pairs = get_pairs(prompt, self.parser)

        prompt_embeds, eid, _, _ = self.get_prompt_embeds_with_eid(prompt)
        prompt_embeds = prompt_embeds.clone()
        self.candidate_embs = self.candidate_embs.to(
            device=self.device, dtype=prompt_embeds.dtype
        )

        original_pair_embeds = []

        for pid, pair in enumerate(pairs):
            if pair["concept"] == pair["subject"]:
                continue

            attr_indices, obj_indices = self.get_attribute_object_indices(prompt, pair, text_inds)

            if obj_indices is None or len(obj_indices) == 0:
                print(f"[WARN] subject '{pair['subject']}' 未匹配到 token，跳过。")
                continue

            if attr_indices is None or len(attr_indices) == 0:
                print(f"[WARN] attribute part of concept '{pair['concept']}' 未匹配到 token，跳过。")
                continue

            alpha = float(lambda_pos) if use_pos else 0.0
            beta = float(lambda_neg) if use_neg else 0.0

            center = prompt_embeds[:, obj_indices, :].mean(dim=1, keepdim=True)      # [1,1,D]
            attribute = prompt_embeds[:, attr_indices, :].mean(dim=1, keepdim=True)  # [1,1,D]

            if return_original:
                original_pair_embeds.append({
                    "pair": pair,
                    "attr_indices": list(attr_indices),
                    "obj_indices": list(obj_indices),
                    "original_attribute": attribute.squeeze(1).clone().detach(),  # [1, D]
                    "original_object": center.squeeze(1).clone().detach(),         # [1, D]
                })

            if neighbor == "feature":
                if pair["subject"] not in list(self.candidates):
                    candidates = np.array(list(self.candidates) + [pair["subject"]])
                    candidate_embs = torch.cat([self.candidate_embs, center.squeeze(1)], dim=0)
                else:
                    candidates = np.array(self.candidates)
                    candidate_embs = self.candidate_embs

                sim = torch.nn.functional.cosine_similarity(center[0], candidate_embs)

                topk_num = min(int(K), sim.numel())
                topk_idx = torch.topk(sim, k=topk_num, largest=True).indices.detach().cpu().tolist()

                cand_arr = np.asarray(candidates)
                pos_ety = cand_arr[topk_idx[0:1]] if K == 1 else cand_arr[topk_idx]

                replace_ratio = float(neighbor_replace_ratio)
                if replace_ratio > 0 and len(pos_ety) > 0:
                    rng = random.Random(int(neighbor_replace_seed) + int(pid))

                    pos_ety = list(pos_ety)
                    num_to_replace = int(round(len(pos_ety) * replace_ratio))
                    num_to_replace = min(max(num_to_replace, 0), len(pos_ety))

                    if num_to_replace > 0:
                        replace_positions = rng.sample(range(len(pos_ety)), num_to_replace)

                        forbidden = set([str(x) for x in pos_ety] + [str(pair["subject"])])
                        pool = [str(x) for x in cand_arr.tolist() if str(x) not in forbidden]

                        if len(pool) < num_to_replace:
                            pool = [str(x) for x in cand_arr.tolist() if str(x) != str(pair["subject"])]

                        if len(pool) > 0:
                            if len(pool) >= num_to_replace:
                                sampled_replacements = rng.sample(pool, num_to_replace)
                            else:
                                sampled_replacements = [rng.choice(pool) for _ in range(num_to_replace)]

                            for rp, new_neighbor in zip(replace_positions, sampled_replacements):
                                pos_ety[rp] = new_neighbor

                    pos_ety = np.asarray(pos_ety)

            elif neighbor == "bert":
                masked_prompt = " ".join([pair["concept"], "and a [MASK]."])
                pos_ety = []
                outputs = self.unmasker(masked_prompt, top_k=5)
                for output in outputs:
                    word = output["token_str"].strip("#")
                    pos_ety.append(word)
                pos_ety = np.asarray(pos_ety)
            else:
                pos_ety = np.asarray([pair["subject"]])

            uncond_embeds = [self.get_eot(str(pos), -1) for pos in pos_ety]  # list of [1,1,D]

            positive = [pair["concept"].replace(pair["subject"], str(ety)) for ety in pos_ety]
            positive_embeds = [self.get_eot(pos, -1) for pos in positive]
            pull_direction = [pe - uc for pe, uc in zip(positive_embeds, uncond_embeds)]
            pull_direction = torch.cat(pull_direction, dim=1).mean(dim=1).squeeze()  # [D]

            modified_object = center.squeeze(1).clone()   # [1, D]
            modified_object = modified_object + pull_direction.unsqueeze(0) * alpha

            if use_neg:
                neg_diffs = []

                for outid, outpair in enumerate(pairs):
                    if outid == pid or outpair["concept"] == outpair["subject"]:
                        continue

                    negative = [
                        outpair["concept"].replace(outpair["subject"], str(ety))
                        for ety in pos_ety
                    ]
                    negative_embeds = [self.get_eot(neg, -1) for neg in negative]

                    diffs = [ne - uc for ne, uc in zip(negative_embeds, uncond_embeds)]
                    diffs_cat = torch.cat(diffs, dim=1)  # [1, N, D]
                    neg_diffs.append(diffs_cat)

                if len(neg_diffs) > 0:
                    neg_stack = torch.stack(neg_diffs, dim=0)             # [J, 1, N, D]
                    push_direction = neg_stack.mean(dim=2).mean(dim=0)    # [1, 1, D]
                    push_direction = push_direction.squeeze(0).squeeze(0) # [D]

                    modified_object = modified_object - push_direction.unsqueeze(0) * beta

            for idx in obj_indices:
                prompt_embeds[:, idx] = modified_object

            modified_attribute = attribute.squeeze(1) + modified_object   # [1, D]

            for idx in attr_indices:
                prompt_embeds[:, idx] = modified_attribute

        prompt_embeds = prompt_embeds.clone().detach()

        prompt_embeds_no_eot = torch.cat(
            [
                prompt_embeds[:, :self.eot_index, :],
                prompt_embeds[:, self.eot_index + 1:, :],
            ],
            dim=1,
        )  # [1, T-1, D]

        if return_original:
            return prompt_embeds, prompt_embeds_no_eot, original_pair_embeds

        return prompt_embeds, prompt_embeds_no_eot

    def get_eot(self, prompt, tok_no=0, tok_num=1):
        # eot_no = -1: first word before eot
        # eot_no =  0: first eot
        prompt = check_prompt(prompt)
        key = (prompt, int(tok_no), int(tok_num))

        if key in self.eot_cache:
            return self.eot_cache[key].clone()

        prompt_embs, eot_id, _, _ = self.get_prompt_embeds_with_eid(prompt)
        if prompt_embs.size(1) <= eot_id + tok_no:
            print("⚠️ error：index oput")
        target_embs = prompt_embs[:, eot_id + tok_no:eot_id + tok_no + tok_num]

        self.eot_cache[key] = target_embs.detach()
        return target_embs


def find_sublist_indices(full_ids, sub_ids):
    for i in range(len(full_ids) - len(sub_ids) + 1):
        if full_ids[i:i + len(sub_ids)] == sub_ids:
            return list(range(i, i + len(sub_ids)))
    return []
