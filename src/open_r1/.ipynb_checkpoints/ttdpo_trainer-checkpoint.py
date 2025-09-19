import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers import Trainer
from trl.trainer.dpo_trainer import DPOTrainer, DataCollatorForPreference#, maybe_extract_prompt, maybe_apply_chat_template
from datasets import Dataset, IterableDataset
from accelerate import PartialState
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.utils import pad, pad_to_length
from typing import Union, Literal, Tuple, List, Dict
from accelerate import PartialState
# from trl.data_utils import apply_chat_template
import warnings
from collections import defaultdict, deque
from collections.abc import Sequence
from itertools import takewhile
from typing import Any, Callable, Optional, TypeVar, Union

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.types
from datasets import Dataset, DatasetDict
from transformers import PreTrainedTokenizerBase
from torch.utils.data import DataLoader
from transformers.data.data_collator import DataCollatorMixin
import torch
from torch import nn
    
from typing import Any, Dict, List, Optional, Union
import torch
from torch.utils.data import DataLoader
from accelerate.utils import tqdm
from transformers.data.data_collator import DataCollatorMixin
from transformers import PreTrainedTokenizerBase#, TrainerCallback #, EvalLoopOutput
from datasets import Dataset, IterableDataset
from transformers.trainer_callback import TrainerCallback
import numpy as np

# -------------------------------------------------------------
# 1. True-Triplet loss (배치 단위)penalty_h
# -------------------------------------------------------------
# def true_triplet_dpo_loss(
#     logp_c: torch.Tensor, logp_h: torch.Tensor, logp_e: torch.Tensor,
#     ref_c : torch.Tensor, ref_h: torch.Tensor, ref_e: torch.Tensor,
#     beta: float = 1.0
# ) -> torch.Tensor:
#     """
#       ℓ1 = log( 1 + e^{β g(h,c)} + e^{β g(e,c)} )
#       ℓ2 = log( 1 + e^{β g(e,h)} )
#       g(j,i) = (logπ - logπ_ref)_j  − (logπ - logπ_ref)_i
#     Inputs assume shape (B,)
#     """
#     rc = (logp_h - ref_h) - (logp_c - ref_c)      # g(h,c) reward
#     re = (logp_e - ref_e) - (logp_c - ref_c)      # g(e,c)
#     rh = (logp_e - ref_e) - (logp_h - ref_h)      # g(e,h)

#     l1 = torch.log1p(torch.exp(beta * rc) + torch.exp(beta * re)) # 이 안에 같이 있어야 joint-prob
#     l2 = torch.log1p(torch.exp(beta * rh))
#     return l1 + l2 

def true_triplet_dpo_loss(
    logp_c: torch.Tensor, logp_h: torch.Tensor, logp_e: torch.Tensor,
    ref_c : torch.Tensor, ref_h: torch.Tensor, ref_e: torch.Tensor,
    penalty_h: torch.Tensor, penalty_e: torch.Tensor,
    beta: float = 1.0
) -> torch.Tensor:
    """
      ℓ1 = log( 1 + e^{β g(h,c)} + e^{β g(e,c)} )
      ℓ2 = log( 1 + e^{β g(e,h)} )
      g(j,i) = (logπ - logπ_ref)_j  − (logπ - logπ_ref)_i
    Inputs assume shape (B,)
    """
    rc = (logp_h - ref_h) - (logp_c - ref_c)      # g(h,c) reward
    re = (logp_e - ref_e) - (logp_c - ref_c)      # g(e,c)
    rh = (logp_e - ref_e) - (logp_h - ref_h)      # g(e,h)

    l1 = torch.log1p(torch.exp(penalty_h * beta * rc) + torch.exp(penalty_e * beta * re)) # 이 안에 같이 있어야 joint-prob
    l2 = torch.log1p(torch.exp(beta * rh))
    return l1 + l2 


def extract_prompt(example: dict[str, Sequence]) -> dict[str, Sequence]:
    r"""
    Extracts the shared prompt from a preference data example, where the prompt is implicit within both the chosen and
    rejected completions.

    For more details, see [`maybe_extract_prompt`].
    """
    for idx in range(min(len(example["chosen"]), len(example["rejected_hard"]))):
        if example["chosen"][idx] != example["rejected_hard"][idx]:
            if example["chosen"][idx - 1] == " ":  # remove space before the prompt
                idx -= 1
            break
    return {
        "prompt": example["chosen"][:idx],
        "chosen": example["chosen"][idx:],
        "rejected_hard": example["rejected_hard"][idx:],
        "rejected_easy": example["rejected_easy"][idx:],
    }


def maybe_extract_prompt(example: dict[str, list]) -> dict[str, list]:

    if "chosen" not in example or "rejected_hard" not in example:  # not a preference example
        return example
    if "prompt" in example:
        # Both conversational or both non-conversational
        chosen_conv = is_conversational({"chosen": example["chosen"]})
        prompt_conv = is_conversational({"prompt": example["prompt"]})
        if (chosen_conv and prompt_conv) or (not chosen_conv and not prompt_conv):
            # print("***나야나")
            return example
    output = extract_prompt({"chosen": example["chosen"], "rejected_hard": example["rejected_hard"], "rejected_easy": example["rejected_easy"]})    
    # print("****",output.keys())
    return output



def is_conversational(example: dict[str, Any]) -> bool:
    r"""
    Check if the example is in a conversational format.

    Args:
        example (`dict[str, Any]`):
            A single data entry of a dataset. The example can have different keys depending on the dataset type.

    Returns:
        `bool`:
            `True` if the data is in a conversational format, `False` otherwise.

    Examples:

    ```python
    >>> example = {"prompt": [{"role": "user", "content": "What color is the sky?"}]}
    >>> is_conversational(example)
    True

    >>> example = {"prompt": "The sky is"}
    >>> is_conversational(example)
    False
    ```
    """
    supported_keys = ["prompt", "chosen", "rejected", "completion", "messages", "rejected_hard", "rejected_easy"]
    example_keys = {key for key in example.keys() if key in supported_keys}

    # It must have one of the supported keys
    if example_keys:
        key = example_keys.pop()  # take the first supported key
        maybe_messages = example[key]
        # It must be a list of messages
        if isinstance(maybe_messages, list):
            maybe_message = maybe_messages[0]
            # Each message must a list of dictionaries with keys "role" and "content"
            if isinstance(maybe_message, dict) and "role" in maybe_message and "content" in maybe_message:
                return True

    return False

def apply_chat_template(
    example: dict[str, list[dict[str, str]]],
    tokenizer: PreTrainedTokenizerBase,
    tools: Optional[list[Union[dict, Callable]]] = None,
) -> dict[str, str]:
    r"""
    Apply a chat template to a conversational example along with the schema for a list of functions in `tools`.

    For more details, see [`maybe_apply_chat_template`].
    """
    # Check that the example has the correct keys
    supported_keys = ["prompt", "chosen", "rejected", "completion", "messages", "label", "rejected_hard", "rejected_easy"]
    example_keys = {key for key in example.keys() if key in supported_keys}
    if example_keys not in [
        {"messages"},  # language modeling
        {"prompt"},  # prompt-only
        {"prompt", "completion"},  # prompt-completion
        {"prompt", "chosen", "rejected"},  # preference
        {"chosen", "rejected"},  # preference with implicit prompt
        {"prompt", "completion", "label"},  # unpaired preference
        {"prompt", "chosen", "rejected_hard", "rejected_easy"},  # unpaired preference
    ]:
        raise KeyError(f"Invalid keys in the example: {example_keys}")

    # Apply the chat template to the whole conversation
    if "messages" in example:
        messages = tokenizer.apply_chat_template(example["messages"], tools=tools, tokenize=False)

    # Apply the chat template to the prompt, adding the generation prompt
    if "prompt" in example:
        last_role = example["prompt"][-1]["role"]
        if last_role == "user":
            add_generation_prompt = True
            continue_final_message = False
        elif last_role == "assistant":
            add_generation_prompt = False
            continue_final_message = True
        else:
            raise ValueError(f"Invalid role in the last message: {last_role}")
        prompt = tokenizer.apply_chat_template(
            example["prompt"],
            tools=tools,
            continue_final_message=continue_final_message,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    # Apply the chat template to the entire prompt + completion
    if "prompt" in example:  # explicit prompt and prompt-completion case
        if "chosen" in example:
            prompt_chosen = tokenizer.apply_chat_template(
                example["prompt"] + example["chosen"], tools=tools, tokenize=False
            )
            # DeepSeek-R1 inserts a <think> token when using `add_generation_prompt`, which can cause discrepancies
            # between the prompt alone and the combined prompt+completion. To ensure consistency, we extract the
            # common prefix between the two. In most cases, this is a no-op.
            prompt = "".join(x for x, _ in takewhile(lambda x: x[0] == x[1], zip(prompt, prompt_chosen)))

            chosen = prompt_chosen[len(prompt) :]
        if "rejected" in example and "prompt" in example:  # explicit prompt
            prompt_rejected = tokenizer.apply_chat_template(
                example["prompt"] + example["rejected"], tools=tools, tokenize=False
            )
            # Handle DeepSeek-R1 <think> token, see the above comment for details
            prompt = "".join(x for x, _ in takewhile(lambda x: x[0] == x[1], zip(prompt, prompt_rejected)))
            rejected = prompt_rejected[len(prompt) :]
        if "completion" in example:
            prompt_completion = tokenizer.apply_chat_template(
                example["prompt"] + example["completion"], tools=tools, tokenize=False
            )
            # Handle DeepSeek-R1 <think> token, see the above comment for details
            prompt = "".join(x for x, _ in takewhile(lambda x: x[0] == x[1], zip(prompt, prompt_completion)))
            completion = prompt_completion[len(prompt) :]
            
        if "rejected_hard" in example and "prompt" in example:  # explicit prompt
            prompt_rejected = tokenizer.apply_chat_template(
                example["prompt"] + example["rejected_hard"], tools=tools, tokenize=False
            )
            # Handle DeepSeek-R1 <think> token, see the above comment for details
            prompt = "".join(x for x, _ in takewhile(lambda x: x[0] == x[1], zip(prompt, prompt_rejected)))
            rejected_hard = prompt_rejected[len(prompt) :]
            
        if "rejected_easy" in example and "prompt" in example:  # explicit prompt
            prompt_rejected = tokenizer.apply_chat_template(
                example["prompt"] + example["rejected_easy"], tools=tools, tokenize=False
            )
            # Handle DeepSeek-R1 <think> token, see the above comment for details
            prompt = "".join(x for x, _ in takewhile(lambda x: x[0] == x[1], zip(prompt, prompt_rejected)))
            rejected_easy = prompt_rejected[len(prompt) :]
            
    else:  # implicit prompt case
        if "chosen" in example:
            chosen = tokenizer.apply_chat_template(example["chosen"], tools=tools, tokenize=False)
        if "rejected_hard" in example:
            rejected_hard = tokenizer.apply_chat_template(example["rejected_hard"], tools=tools, tokenize=False)
        if "rejected_easy" in example:
            rejected_easy = tokenizer.apply_chat_template(example["rejected_easy"], tools=tools, tokenize=False)

    # Extract the completion by removing the prompt part from the prompt-completion string
    output = {}
    if "messages" in example:
        output["text"] = messages
    if "prompt" in example:
        output["prompt"] = prompt
    if "chosen" in example:
        output["chosen"] = chosen
    if "rejected" in example:
        output["rejected"] = rejected
    if "completion" in example:
        output["completion"] = completion
    if "label" in example:
        output["label"] = example["label"]
    if "rejected_hard" in example:
        output["rejected_hard"] = rejected_hard
    if "rejected_easy" in example:
        output["rejected_easy"] = rejected_easy

    return output


def maybe_apply_chat_template(
    example: dict[str, list[dict[str, str]]],
    tokenizer: PreTrainedTokenizerBase,
    tools: Optional[list[Union[dict, Callable]]] = None,
) -> dict[str, str]:
    r"""
    If the example is in a conversational format, apply a chat template to it.

    Args:
        example (`dict[str, list[dict[str, str]]`):
            Dictionary representing a single data entry of a conversational dataset. Each data entry can have different
            keys depending on the dataset type. The supported dataset types are:

                - Language modeling dataset: `"messages"`.
                - Prompt-only dataset: `"prompt"`.
                - Prompt-completion dataset: `"prompt"` and `"completion"`.
                - Preference dataset: `"prompt"`, `"chosen"`, and `"rejected"`.
                - Preference dataset with implicit prompt: `"chosen"` and `"rejected"`.
                - Unpaired preference dataset: `"prompt"`, `"completion"`, and `"label"`.

            For keys `"messages"`, `"prompt"`, `"chosen"`, `"rejected"`, and `"completion"`, the values are lists of
            messages, where each message is a dictionary with keys `"role"` and `"content"`.
        tokenizer (`PreTrainedTokenizerBase`):
            Tokenizer to apply the chat template with.
        tools (`list[Union[dict, Callable]]` or `None`, *optional*, defaults to `None`):
            A list of tools (callable functions) that will be accessible to the model. If the template does not support
            function calling, this argument will have no effect

    Returns:
        `dict[str, str]`:
            Formatted example with the chat template applied.

    Notes:
        - This function does not alter the keys, except for Language modeling dataset, where `"messages"` is replaced
        by `"text"`.

        - In case of prompt-only data, if the last role is `"user"`, the generation prompt is added to the prompt.
        Else, if the last role is `"assistant"`, the final message is continued.

    Example:

    ```python
    >>> from transformers import AutoTokenizer

    >>> tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-128k-instruct")
    >>> example = {
    ...     "prompt": [{"role": "user", "content": "What color is the sky?"}],
    ...     "completion": [{"role": "assistant", "content": "It is blue."}],
    ... }
    >>> apply_chat_template(example, tokenizer)
    {'prompt': '<|user|>\nWhat color is the sky?<|end|>\n<|assistant|>\n', 'completion': 'It is blue.<|end|>\n<|endoftext|>'}
    ```
    """
    if is_conversational(example):
        return apply_chat_template(example, tokenizer, tools)
    else:
        return example



class DataCollatorForTripletPreference(DataCollatorForPreference):
    """
    Data collator handling triplet preference: chosen, rejected_hard, rejected_easy.
    """
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def torch_call(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        # 1) 모두 Tensor 로 바꿔 놓기
        prompt_ids   = [torch.tensor(ex["prompt_input_ids"]) for ex in examples]
        prompt_masks = [torch.ones_like(x) for x in prompt_ids]

        chosen_ids   = [torch.tensor(ex["chosen_input_ids"]) for ex in examples]
        chosen_masks = [torch.ones_like(x) for x in chosen_ids]

        hard_ids     = [torch.tensor(ex["rejected_hard_input_ids"]) for ex in examples]
        hard_masks   = [torch.ones_like(x) for x in hard_ids]

        easy_ids     = [torch.tensor(ex["rejected_easy_input_ids"]) for ex in examples]
        easy_masks   = [torch.ones_like(x) for x in easy_ids]

        # 2) *세 그룹 전체* 를 훑어서 가장 긴 completion 길이를 뽑는다
        comp_lens = [x.size(0) for x in chosen_ids + hard_ids + easy_ids]
        comp_max = max(comp_lens)

        # 3) prompt 쪽은 기존대로 left-pad
        out = {}
        out["prompt_input_ids"]      = pad(prompt_ids,   padding_value=self.pad_token_id, padding_side="left")
        out["prompt_attention_mask"] = pad(prompt_masks, padding_value=0,                 padding_side="left")

        # 4) completion 계열(원본, hard, easy)은 모두 comp_max 로 한 번에 패딩
        def pad_to_comp_max(tensors):
            # pad() 의 기본이 right-pad 이므로, just pad to comp_max
            return pad(tensors, padding_value=self.pad_token_id)  \
                   if isinstance(tensors[0], torch.Tensor) else None

        def pad_mask_to_comp_max(masks):
            return pad(masks, padding_value=0)

        out["chosen_input_ids"]               = pad_to_comp_max(
                                                    [pad_to_length(x, comp_max, self.pad_token_id)
                                                     if x.size(0)!=comp_max else x
                                                     for x in chosen_ids])
        out["chosen_attention_mask"]          = pad_mask_to_comp_max(
                                                    [pad_to_length(m, comp_max, 0)
                                                     if m.size(0)!=comp_max else m
                                                     for m in chosen_masks])

        out["rejected_hard_input_ids"]        = pad_to_comp_max(
                                                    [pad_to_length(x, comp_max, self.pad_token_id)
                                                     if x.size(0)!=comp_max else x
                                                     for x in hard_ids])
        out["rejected_hard_attention_mask"]   = pad_mask_to_comp_max(
                                                    [pad_to_length(m, comp_max, 0)
                                                     if m.size(0)!=comp_max else m
                                                     for m in hard_masks])

        out["rejected_easy_input_ids"]        = pad_to_comp_max(
                                                    [pad_to_length(x, comp_max, self.pad_token_id)
                                                     if x.size(0)!=comp_max else x
                                                     for x in easy_ids])
        out["rejected_easy_attention_mask"]   = pad_mask_to_comp_max(
                                                    [pad_to_length(m, comp_max, 0)
                                                     if m.size(0)!=comp_max else m
                                                     for m in easy_masks])
        # print("*** collator sees keys:", examples[0].keys())
        # print("*** padded shapes:",
        #       out["chosen_input_ids"].shape,
        #       out["rejected_hard_input_ids"].shape,
        #       out["rejected_easy_input_ids"].shape)
        return out
    
class TripletDPOTrainer(DPOTrainer):
    """
    Triplet-based DPO Trainer: learns pos > hard_neg > easy_neg (and pos > easy_neg) in three DPO pairs.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # collator 교체
        self.data_collator = DataCollatorForTripletPreference(pad_token_id=self.padding_value)

    def _prepare_dataset(
        self,
        dataset: Union[Dataset, IterableDataset],
        processing_class: AutoTokenizer,
        args: DPOConfig,
        dataset_name: str
    ) -> Union[Dataset, IterableDataset]:
        map_kwargs = {}
        if isinstance(dataset, Dataset):
            map_kwargs['num_proc'] = args.dataset_num_proc
            map_kwargs['writer_batch_size'] = 10

        with PartialState().main_process_first():
            # 1) prompt 추출
            if isinstance(dataset, Dataset):
                map_kwargs['desc'] = f"Extracting prompt in {dataset_name} dataset"
            dataset = dataset.map(maybe_extract_prompt, **map_kwargs)

            # 2) triplet용 chat template
            if isinstance(dataset, Dataset):
                map_kwargs['desc'] = f"Applying triplet chat template to {dataset_name} dataset"
            dataset = dataset.map(
                maybe_apply_chat_template,
                fn_kwargs={'tokenizer': processing_class, 'tools': args.tools},
                **map_kwargs
            )

            # 3) 토크나이즈 및 column 제거
            if isinstance(dataset, Dataset):
                map_kwargs['desc'] = f"Tokenizing {dataset_name} dataset"
            dataset = dataset.map(
                self.tokenize_row_triplet,
                remove_columns=["prompt", "chosen", "rejected_hard", "rejected_easy"],
                fn_kwargs={
                    'processing_class': processing_class,
                    'max_prompt_length': args.max_prompt_length,
                    'max_completion_length': args.max_completion_length,
                    'add_special_tokens': False,
                },
                **map_kwargs
            )

        return dataset

    @staticmethod
    def tokenize_row_triplet(
        features: dict[str, str],
        processing_class: PreTrainedTokenizerBase,
        max_prompt_length: Optional[int] = None,
        max_completion_length: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> dict[str, list[int]]:
        """
        Triplet 전용 tokenize_row:
          - prompt
          - chosen
          - rejected_hard
          - rejected_easy
        를 모두 토크나이즈해서 *_input_ids 로 반환하자.
        """
        tokenizer = processing_class

        # 1) 원본 텍스트 분리
        prompt = features["prompt"]
        chosen = features["chosen"]
        hard   = features["rejected_hard"]
        easy   = features["rejected_easy"]

        # 2) prompt 토크나이즈
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if add_special_tokens:
            if tokenizer.bos_token_id is not None:
                prompt_ids = [tokenizer.bos_token_id] + prompt_ids
            if tokenizer.eos_token_id is not None:
                prompt_ids = prompt_ids + [tokenizer.eos_token_id]
        if max_prompt_length is not None:
            prompt_ids = prompt_ids[-max_prompt_length:]

        # 3) completion 토크나이즈 (chosen/hard/easy) + eos
        def tok_and_trunc(text):
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if tokenizer.eos_token_id is not None:
                ids = ids + [tokenizer.eos_token_id]
            if max_completion_length is not None:
                ids = ids[:max_completion_length]
            return ids

        chosen_ids = tok_and_trunc(chosen)
        hard_ids   = tok_and_trunc(hard)
        easy_ids   = tok_and_trunc(easy)

        return {
            "prompt_input_ids":           prompt_ids,
            "chosen_input_ids":           chosen_ids,
            "rejected_hard_input_ids":    hard_ids,
            "rejected_easy_input_ids":    easy_ids,
        }
    
    def get_train_dataloader(self) -> DataLoader:
        # precompute_ref_log_probs 옵션이 켜진 경우
        if self.precompute_ref_log_probs and not self._precomputed_train_ref_log_probs:
            batch_size = self.args.precompute_ref_batch_size or self.args.per_device_train_batch_size
            params = {
                "batch_size": batch_size,
                "collate_fn": self.data_collator,
                "num_workers": self.args.dataloader_num_workers,
                "pin_memory": self.args.dataloader_pin_memory,
                "shuffle": False,
            }
            loader = self.accelerator.prepare(DataLoader(self.train_dataset, **params))

            all_rc  = []
            all_rh  = []
            all_re  = []
            for batch in tqdm(loader, desc="Triplet ref log probs"):
                # 1) chosen vs hard
                b1 = {
                    "prompt_input_ids":       batch["prompt_input_ids"],
                    "prompt_attention_mask":  batch["prompt_attention_mask"],
                    "chosen_input_ids":       batch["chosen_input_ids"],
                    "chosen_attention_mask":  batch["chosen_attention_mask"],
                    "rejected_input_ids":     batch["rejected_hard_input_ids"],
                    "rejected_attention_mask":batch["rejected_hard_attention_mask"],
                    "chosen_rating"          :batch["chosen_rating"],
                    "hard_rejected_rating"   :batch["hard_rejected_rating"],
                    "easy_rejected_rating"   :batch["easy_rejected_rating"],
                }
                rc1, rr1 = self.compute_ref_log_probs(b1)
                # 2) chosen vs easy
                b2 = {
                    "prompt_input_ids":       batch["prompt_input_ids"],
                    "prompt_attention_mask":  batch["prompt_attention_mask"],
                    "chosen_input_ids":       batch["chosen_input_ids"],
                    "chosen_attention_mask":  batch["chosen_attention_mask"],
                    "rejected_input_ids":     batch["rejected_easy_input_ids"],
                    "rejected_attention_mask":batch["rejected_easy_attention_mask"],
                    "chosen_rating"          :batch["chosen_rating"],
                    "hard_rejected_rating"   :batch["hard_rejected_rating"],
                    "easy_rejected_rating"   :batch["easy_rejected_rating"],
                }
                _, rr2 = self.compute_ref_log_probs(b2)

                rc1, rr1, rr2 = self.accelerator.gather_for_metrics((rc1, rr1, rr2))
                all_rc.append(rc1.cpu())
                all_rh.append(rr1.cpu())
                all_re.append(rr2.cpu())

                empty_cache()
                self.accelerator.free_memory()

            # 컬럼으로 붙여주기
            self.train_dataset = self.train_dataset.add_column(
                "ref_chosen_logps",     torch.cat(all_rc).numpy()
            )
            self.train_dataset = self.train_dataset.add_column(
                "ref_rejected_hard_logps", torch.cat(all_rh).numpy()
            )
            self.train_dataset = self.train_dataset.add_column(
                "ref_rejected_easy_logps", torch.cat(all_re).numpy()
            )
            self._precomputed_train_ref_log_probs = True

        return super().get_train_dataloader()

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if self.precompute_ref_log_probs and not self._precomputed_eval_ref_log_probs:
            batch_size = self.args.precompute_ref_batch_size or self.args.per_device_eval_batch_size
            params = {
                "batch_size": batch_size,
                "collate_fn": self.data_collator,
                "num_workers": self.args.dataloader_num_workers,
                "pin_memory": self.args.dataloader_pin_memory,
                "shuffle": False,
            }
            loader = self.accelerator.prepare(DataLoader(dataset, **params))

            all_rc, all_rh, all_re = [], [], []
            for batch in tqdm(loader, desc="Triplet eval ref log probs"):
                # same as above: two compute_ref_log_probs calls
                b1 = {
                    "prompt_input_ids":       batch["prompt_input_ids"],
                    "prompt_attention_mask":  batch["prompt_attention_mask"],
                    "chosen_input_ids":       batch["chosen_input_ids"],
                    "chosen_attention_mask":  batch["chosen_attention_mask"],
                    "rejected_input_ids":     batch["rejected_hard_input_ids"],
                    "rejected_attention_mask":batch["rejected_hard_attention_mask"],
                    "chosen_rating"          :batch["chosen_rating"],
                    "hard_rejected_rating"   :batch["hard_rejected_rating"],
                    "easy_rejected_rating"   :batch["easy_rejected_rating"],
                }
                rc1, rr1 = self.compute_ref_log_probs(b1)
                b2 = {
                    "prompt_input_ids":       batch["prompt_input_ids"],
                    "prompt_attention_mask":  batch["prompt_attention_mask"],
                    "chosen_input_ids":       batch["chosen_input_ids"],
                    "chosen_attention_mask":  batch["chosen_attention_mask"],
                    "rejected_input_ids":     batch["rejected_easy_input_ids"],
                    "rejected_attention_mask":batch["rejected_easy_attention_mask"],
                    "chosen_rating"          :batch["chosen_rating"],
                    "hard_rejected_rating"   :batch["hard_rejected_rating"],
                    "easy_rejected_rating"   :batch["easy_rejected_rating"],
                }
                _, rr2 = self.compute_ref_log_probs(b2)

                rc1, rr1, rr2 = self.accelerator.gather_for_metrics((rc1, rr1, rr2))
                all_rc.append(rc1.cpu())
                all_rh.append(rr1.cpu())
                all_re.append(rr2.cpu())

            # eval_dataset 컬럼 추가
            eval_dataset = dataset.add_column("ref_chosen_logps",     torch.cat(all_rc).numpy())
            eval_dataset = eval_dataset.add_column("ref_rejected_hard_logps", torch.cat(all_rh).numpy())
            eval_dataset = eval_dataset.add_column("ref_rejected_easy_logps", torch.cat(all_re).numpy())
            if self.eval_dataset is not None:
                self.eval_dataset = eval_dataset
            self._precomputed_eval_ref_log_probs = True
            dataset = eval_dataset

        return super().get_eval_dataloader(eval_dataset=dataset)


    # def preference_score(self, chosen_score, rejected_score, alpha=1.0):
    #     delta = chosen_score - rejected_score
    #     if delta > 0:
    #         weight = 1
    #     else: # rejected의 논리적 지수가 더 크다면 
    #         weight = 1 / (1 + torch.exp(-alpha * delta))
    #     return weight
    def preference_score(self, chosen_scores, rejected_scores, alpha=1.0):
        # 차이 계산
        delta = chosen_scores - rejected_scores  # shape: (B,)

        # chosen > rejected인 경우에는 1
        greater_mask = delta > 0
        result = torch.zeros_like(delta)

        # 조건에 따라 값 설정
        result[greater_mask] = 1.0
        result[~greater_mask] = torch.sigmoid(alpha * delta[~greater_mask])

        return result
    
    # ------------- (1) 세 로그-확률 구하기 --------------------
    def concatenated_forward_triplet(
        self,
        model,
        batch: Dict[str, torch.Tensor],
        is_ref_model: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        chosen(c) / hard(h) / easy(e) 를 한 번의 forward-pass 로 계산.
        반환:
          { 'logp_c', 'logp_h', 'logp_e', 'mean_logits_*' }
        
         'chosen_rating': '3',
         'rejected_hard_rating': '4',
         'rejected_easy_rating': '3'
        
        """
        # 이성적 점수를 사용할 경우
        score_c = batch["chosen_rating"] # B 
        score_h = batch["rejected_hard_rating"]
        score_e = batch["rejected_easy_rating"]
        penalty_h = preference_score(score_c, score_h) #torch.sigmoid(torch.abs(score_c-score_h)) #B, 같으면 0.5 
        penalty_e = preference_score(score_c, score_e)
        
        
        
        
        
        # (a) prompt 는 모든 completion 과 공유
        prompt_ids   = batch["prompt_input_ids"]
        prompt_mask  = batch["prompt_attention_mask"]

        # (b) completion 3종 concatenate
        ids_c, mask_c = batch["chosen_input_ids"],           batch["chosen_attention_mask"]
        ids_h, mask_h = batch["rejected_hard_input_ids"],    batch["rejected_hard_attention_mask"]
        ids_e, mask_e = batch["rejected_easy_input_ids"],    batch["rejected_easy_attention_mask"]

        # completion 길이 맞춰 pad
        max_len = max(ids_c.size(1), ids_h.size(1), ids_e.size(1))
        padv = self.padding_value
        def _pad(t, mv): return F.pad(t, (0, max_len - t.size(1)), value=mv)

        ids  = torch.cat([_pad(ids_c,padv), _pad(ids_h,padv), _pad(ids_e,padv)], dim=0)
        mask = torch.cat([_pad(mask_c,0),  _pad(mask_h,0),   _pad(mask_e,0)],   dim=0)
        prom = torch.cat([prompt_ids]*3,  dim=0)
        pmask= torch.cat([prompt_mask]*3, dim=0)

        # Decoder-only 가정(encoder-decoder 는 비슷한 방식으로 조정)
        inp   = torch.cat([prom, ids], dim=1)
        amask = torch.cat([pmask, mask], dim=1)

        outputs = model(input_ids=inp, attention_mask=amask, use_cache=False)
        logits  = outputs.logits         # (3B, L, V)

        # label shift
        labels = torch.roll(inp, shifts=-1, dims=1)
        loss_m = torch.roll(torch.cat([torch.zeros_like(pmask), mask], dim=1), shifts=-1, dims=1).bool()
        labels[~loss_m] = 0
        per_tok_lp = F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        per_tok_lp[~loss_m] = 0
        seq_lp = per_tok_lp.sum(-1)      # (3B,)

        B = prompt_ids.size(0)
        out = {
            "logp_c": seq_lp[:B], #(B,)
            "logp_h": seq_lp[B:2*B], #(B,)
            "logp_e": seq_lp[2*B:], #(B,)
            "mean_logits_c": logits[:B][loss_m[:B]].mean(),
            "mean_logits_h": logits[B:2*B][loss_m[B:2*B]].mean(),
            "mean_logits_e": logits[2*B:][loss_m[2*B:]].mean(),
            "penalty_h" : penalty_h, #(B,)
            "penalty_e" : penalty_e, #(B,)
        }
        return out

    # ------------- (2) ref-logp 다중 반환 --------------------
    def compute_ref_log_probs_multiple(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            if self.ref_model is None:
                with self.null_ref_context():
                    m_out = self.concatenated_forward_triplet(self.model, batch, is_ref_model=True)
            else:
                m_out = self.concatenated_forward_triplet(self.ref_model, batch, is_ref_model=True)
        # return m_out["logp_c"], m_out["logp_h"], m_out["logp_e"]
        return m_out["logp_c"], m_out["logp_h"], m_out["logp_e"], m_out["penalty_h"], m_out["penalty_e"]

    # ------------- (3) get_batch_loss_metrics 재정의 ---------
    def get_batch_loss_metrics(
        self,
        model,
        batch: Dict[str, torch.Tensor],
        train_eval: Literal["train","eval"] = "train",
    ):
        pol = self.concatenated_forward_triplet(model, batch)

        # ref logp
        # ref_c, ref_h, ref_e = self.compute_ref_log_probs_multiple(batch)
        ref_c, ref_h, ref_e, penalty_h, penalty_e = self.compute_ref_log_probs_multiple(batch)
        
        # loss, rewards
        # losses = true_triplet_dpo_loss(
        #     pol["logp_c"], pol["logp_h"], pol["logp_e"],
        #     ref_c, ref_h, ref_e, beta=self.beta
        # )
        losses = true_triplet_dpo_loss(
            pol["logp_c"], pol["logp_h"], pol["logp_e"],
            ref_c, ref_h, ref_e, penalty_h, penalty_e, beta=self.beta
        )
        rew_c = self.beta * (pol["logp_c"] - ref_c).detach()
        rew_h = self.beta * (pol["logp_h"] - ref_h).detach()
        rew_e = self.beta * (pol["logp_e"] - ref_e).detach()

        # -------- metrics dict ---------
        prefix = "" if train_eval=="train" else "eval_"
        metrics = {
            f"{prefix}loss":            losses.mean().item(),
            f"{prefix}reward/c":        rew_c.mean().item(),
            f"{prefix}reward/h":        rew_h.mean().item(),
            f"{prefix}reward/e":        rew_e.mean().item(),
            f"{prefix}acc(c>h)":        (rew_c>rew_h).float().mean().item(),
            f"{prefix}acc(h>e)":        (rew_h>rew_e).float().mean().item(),
            f"{prefix}acc(c>e)":        (rew_c>rew_e).float().mean().item(),
            f"{prefix}logits/c":        pol["mean_logits_c"].item(),
            f"{prefix}logits/h":        pol["mean_logits_h"].item(),
            f"{prefix}logits/e":        pol["mean_logits_e"].item(),
            f"{prefix}penalty_c_h":     penalty_h.float().mean().item(),
            f"{prefix}penalty_c_e":     penalty_e.float().mean().item(),
        }
        return losses.mean(), metrics  
    
    
    
    
    
    
    
    
    
    
    
    
    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In DPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by `DataCollatorForPreference`, hence the override.
        if self._signature_columns is None:
            self._signature_columns = [
            "prompt_input_ids",
            "prompt_attention_mask",

            "chosen_input_ids",
            "chosen_attention_mask",

            "rejected_hard_input_ids",
            "rejected_hard_attention_mask",

            "rejected_easy_input_ids",
            "rejected_easy_attention_mask",
                
            "chosen_rating",
            "rejected_hard_rating",
            "rejected_easy_rating"
            ]