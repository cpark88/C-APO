import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers import Trainer
from trl.trainer.dpo_trainer import DPOTrainer, DataCollatorForPreference#, maybe_extract_prompt, maybe_apply_chat_template
from datasets import Dataset, IterableDataset
from accelerate import PartialState
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.utils import pad, pad_to_length
from typing import Union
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

    
from typing import Any, Dict, List, Optional, Union
import torch
from torch.utils.data import DataLoader
from accelerate.utils import tqdm
from transformers.data.data_collator import DataCollatorMixin
from transformers import PreTrainedTokenizerBase#, TrainerCallback #, EvalLoopOutput
from datasets import Dataset, IterableDataset
from transformers.trainer_callback import TrainerCallback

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
    r"""
    Extracts the shared prompt from a preference data example, where the prompt is implicit within both the chosen and
    rejected completions.

    If the example already contains a `"prompt"` key, the function returns the example as is. Else, the function
    identifies the longest common sequence (prefix) of conversation turns between the "chosen" and "rejected"
    completions and extracts this as the prompt. It then removes this prompt from the respective "chosen" and
    "rejected" completions.

    Args:
        example (`dict[str, list]`):
            A dictionary representing a single data entry in the preference dataset. It must contain the keys
            `"chosen"` and `"rejected"`, where each value is either conversational or standard (`str`).

    Returns:
        `dict[str, list]`: A dictionary containing:
            - `"prompt"`: The longest common prefix between the "chosen" and "rejected" completions.
            - `"chosen"`: The remainder of the "chosen" completion, with the prompt removed.
            - `"rejected"`: The remainder of the "rejected" completion, with the prompt removed.

    Examples:

    ```python
    >>> example = {
    ...     "chosen": [
    ...         {"role": "user", "content": "What color is the sky?"},
    ...         {"role": "assistant", "content": "It is blue."},
    ...     ],
    ...     "rejected": [
    ...         {"role": "user", "content": "What color is the sky?"},
    ...         {"role": "assistant", "content": "It is green."},
    ...     ],
    ... }
    >>> extract_prompt(example)
    {'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
     'chosen': [{'role': 'assistant', 'content': 'It is blue.'}],
     'rejected': [{'role': 'assistant', 'content': 'It is green.'}]}
    ```

    Or, with the `map` method of `datasets.Dataset`:

    ```python
    >>> from trl import extract_prompt
    >>> from datasets import Dataset

    >>> dataset_dict = {
    ...     "chosen": [
    ...         [
    ...             {"role": "user", "content": "What color is the sky?"},
    ...             {"role": "assistant", "content": "It is blue."},
    ...         ],
    ...         [
    ...             {"role": "user", "content": "Where is the sun?"},
    ...             {"role": "assistant", "content": "In the sky."},
    ...         ],
    ...     ],
    ...     "rejected": [
    ...         [
    ...             {"role": "user", "content": "What color is the sky?"},
    ...             {"role": "assistant", "content": "It is green."},
    ...         ],
    ...         [
    ...             {"role": "user", "content": "Where is the sun?"},
    ...             {"role": "assistant", "content": "In the sea."},
    ...         ],
    ...     ],
    ... }
    >>> dataset = Dataset.from_dict(dataset_dict)
    >>> dataset = dataset.map(extract_prompt)
    >>> dataset[0]
    {'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
     'chosen': [{'role': 'assistant', 'content': 'It is blue.'}],
     'rejected': [{'role': 'assistant', 'content': 'It is green.'}]}
    ```
    """
    # Some dataset add a `"prompt"` column, even though the prompt is implicit and included in the "chosen" and
    # "rejected" completions. E.g.:
    # {"prompt": "What color is the sky?",
    #  "chosen": [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is blue."}],
    #  "rejected": [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is green."}]}
    # That's why we check if the prompt is also conversational before deciding not to extract it.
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


    
    
    


# class DataCollatorForTripletPreference(DataCollatorMixin):
#     """
#     Pads prompt / chosen / rejected_hard / rejected_easy for triplet‐based DPO.
#     """
#     def __init__(self, pad_token_id: int):
#         self.pad_token_id = pad_token_id

#     def torch_call(self, examples):
#         # 1) prompt
#         prompt_ids   = [torch.tensor(ex["prompt_input_ids"]) for ex in examples]
#         prompt_masks = [torch.ones_like(x) for x in prompt_ids]

#         # 2) chosen
#         chosen_ids   = [torch.tensor(ex["chosen_input_ids"]) for ex in examples]
#         chosen_masks = [torch.ones_like(x) for x in chosen_ids]

#         # 3) hard negative
#         hard_ids     = [torch.tensor(ex["rejected_hard_input_ids"]) for ex in examples]
#         hard_masks   = [torch.ones_like(x) for x in hard_ids]

#         # 4) easy negative
#         easy_ids     = [torch.tensor(ex["rejected_easy_input_ids"]) for ex in examples]
#         easy_masks   = [torch.ones_like(x) for x in easy_ids]

#         # pad them all
#         out = {}
#         out["prompt_input_ids"]       = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="left")
#         out["prompt_attention_mask"]  = pad(prompt_masks, padding_value=0, padding_side="left")

#         out["chosen_input_ids"]       = pad(chosen_ids, padding_value=self.pad_token_id)
#         out["chosen_attention_mask"]  = pad(chosen_masks, padding_value=0)

#         out["rejected_hard_input_ids"]      = pad(hard_ids, padding_value=self.pad_token_id)
#         out["rejected_hard_attention_mask"] = pad(hard_masks, padding_value=0)

#         out["rejected_easy_input_ids"]      = pad(easy_ids, padding_value=self.pad_token_id)
#         out["rejected_easy_attention_mask"] = pad(easy_masks, padding_value=0)

#         return out    
    
class DataCollatorForTripletPreference(DataCollatorForPreference):
    """
    Data collator handling triplet preference: chosen, rejected_hard, rejected_easy.
    """
#     def torch_call(self, examples):
#         print(">>> collator sees keys:", examples[0].keys())
#         prompt_input_ids   = [torch.tensor(ex['prompt_input_ids'])            for ex in examples]
#         prompt_attention_mask = [torch.ones_like(ids)                         for ids in prompt_input_ids]
#         chosen_input_ids   = [torch.tensor(ex['chosen_input_ids'])            for ex in examples]
#         chosen_attention_mask = [torch.ones_like(ids)                         for ids in chosen_input_ids]
#         hard_input_ids     = [torch.tensor(ex['rejected_hard_input_ids'])     for ex in examples]
#         hard_attention_mask   = [torch.ones_like(ids)                         for ids in hard_input_ids]
#         easy_input_ids     = [torch.tensor(ex['rejected_easy_input_ids'])     for ex in examples]
#         easy_attention_mask   = [torch.ones_like(ids)                         for ids in easy_input_ids]
        
#         return {
#             'prompt_input_ids':          pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side='left'),
#             'prompt_attention_mask':     pad(prompt_attention_mask, padding_value=0, padding_side='left'),
#             'chosen_input_ids':          pad(chosen_input_ids, padding_value=self.pad_token_id),
#             'chosen_attention_mask':     pad(chosen_attention_mask, padding_value=0),
#             'rejected_hard_input_ids':   pad(hard_input_ids, padding_value=self.pad_token_id),
#             'rejected_hard_attention_mask': pad(hard_attention_mask, padding_value=0),
#             'rejected_easy_input_ids':   pad(easy_input_ids, padding_value=self.pad_token_id),
#             'rejected_easy_attention_mask': pad(easy_attention_mask, padding_value=0),
#         }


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

# class TripletDataCollator(DataCollatorMixin):
#     def __init__(self, pad_token_id: int):
#         self.pad_token_id = pad_token_id

#     def torch_call(self, examples):
#         # prompt
#         prompts = [torch.tensor(ex["prompt_input_ids"]) for ex in examples]
#         prompt_masks = [torch.ones_like(x) for x in prompts]
#         # chosen
#         chosens = [torch.tensor(ex["chosen_input_ids"]) for ex in examples]
#         chosen_masks = [torch.ones_like(x) for x in chosens]
#         # hard negative
#         hards = [torch.tensor(ex["rejected_hard_input_ids"]) for ex in examples]
#         hard_masks = [torch.ones_like(x) for x in hards]
#         # easy negative
#         easys = [torch.tensor(ex["rejected_easy_input_ids"]) for ex in examples]
#         easy_masks = [torch.ones_like(x) for x in easys]

#         return {
#             "prompt_input_ids":          pad(prompts, self.pad_token_id, padding_side="left"),
#             "prompt_attention_mask":     pad(prompt_masks, 0, padding_side="left"),
#             "chosen_input_ids":          pad(chosens, self.pad_token_id),
#             "chosen_attention_mask":     pad(chosen_masks, 0),
#             "rejected_hard_input_ids":   pad(hards, self.pad_token_id),
#             "rejected_hard_attention_mask": pad(hard_masks, 0),
#             "rejected_easy_input_ids":   pad(easys, self.pad_token_id),
#             "rejected_easy_attention_mask": pad(easy_masks, 0),
#         }
    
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
            # print("***:", dataset[0].keys())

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
        를 모두 토크나이즈해서 *_input_ids 로 반환합니다.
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
                }
                rc1, rr1 = self.compute_ref_log_probs(b1)
                b2 = {
                    "prompt_input_ids":       batch["prompt_input_ids"],
                    "prompt_attention_mask":  batch["prompt_attention_mask"],
                    "chosen_input_ids":       batch["chosen_input_ids"],
                    "chosen_attention_mask":  batch["chosen_attention_mask"],
                    "rejected_input_ids":     batch["rejected_easy_input_ids"],
                    "rejected_attention_mask":batch["rejected_easy_attention_mask"],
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
    
    
    
#     def get_batch_loss_metrics(self, model, batch, train_eval='train'):
#         # --- Pair 1: chosen > hard
#         b1 = {
#             'prompt_input_ids':      batch['prompt_input_ids'],
#             'prompt_attention_mask': batch['prompt_attention_mask'],
#             'chosen_input_ids':      batch['chosen_input_ids'],
#             'chosen_attention_mask': batch['chosen_attention_mask'],
#             'rejected_input_ids':    batch['rejected_hard_input_ids'],
#             'rejected_attention_mask': batch['rejected_hard_attention_mask'],
#         }
#         o1 = self.concatenated_forward(model, b1)
#         r1 = self.compute_ref_log_probs(b1)
#         loss1, cr1, rr1 = self.dpo_loss(o1['chosen_logps'], o1['rejected_logps'], *r1)

#         # --- Pair 2: hard > easy
#         b2 = {
#             'prompt_input_ids':      batch['prompt_input_ids'],
#             'prompt_attention_mask': batch['prompt_attention_mask'],
#             'chosen_input_ids':      batch['rejected_hard_input_ids'],
#             'chosen_attention_mask': batch['rejected_hard_attention_mask'],
#             'rejected_input_ids':    batch['rejected_easy_input_ids'],
#             'rejected_attention_mask': batch['rejected_easy_attention_mask'],
#         }
#         o2 = self.concatenated_forward(model, b2)
#         r2 = self.compute_ref_log_probs(b2)
#         loss2, cr2, rr2 = self.dpo_loss(o2['chosen_logps'], o2['rejected_logps'], *r2)

#         # --- Pair 3: chosen > easy
#         b3 = {
#             'prompt_input_ids':      batch['prompt_input_ids'],
#             'prompt_attention_mask': batch['prompt_attention_mask'],
#             'chosen_input_ids':      batch['chosen_input_ids'],
#             'chosen_attention_mask': batch['chosen_attention_mask'],
#             'rejected_input_ids':    batch['rejected_easy_input_ids'],
#             'rejected_attention_mask': batch['rejected_easy_attention_mask'],
#         }
#         o3 = self.concatenated_forward(model, b3)
#         r3 = self.compute_ref_log_probs(b3)
#         loss3, cr3, rr3 = self.dpo_loss(o3['chosen_logps'], o3['rejected_logps'], *r3)

#         # --- 총합 & 메트릭
#         total_loss = (loss1 + loss2 + loss3).mean()
#         chosen_rewards  = torch.cat([cr1, cr2, cr3], dim=0)
#         rejected_rewards = torch.cat([rr1, rr2, rr3], dim=0)
#         accs    = (chosen_rewards > rejected_rewards).float()
#         margins = chosen_rewards - rejected_rewards

#         prefix = f"{train_eval}_"
#         metrics = {
#             f"{prefix}rewards/chosen":    self.accelerator.gather_for_metrics(chosen_rewards).mean().item(),
#             f"{prefix}rewards/rejected":  self.accelerator.gather_for_metrics(rejected_rewards).mean().item(),
#             f"{prefix}rewards/accuracies": self.accelerator.gather_for_metrics(accs).mean().item(),
#             f"{prefix}rewards/margins":    self.accelerator.gather_for_metrics(margins).mean().item(),
#             f"{prefix}logps/chosen":      self.accelerator.gather_for_metrics(
#                                              torch.cat([o1['chosen_logps'], o2['chosen_logps'], o3['chosen_logps']])
#                                          ).detach().mean().item(),
#             f"{prefix}logps/rejected":    self.accelerator.gather_for_metrics(
#                                              torch.cat([o1['rejected_logps'], o2['rejected_logps'], o3['rejected_logps']])
#                                          ).detach().mean().item(),
#             f"{prefix}logits/chosen":     self.accelerator.gather_for_metrics(
#                                              torch.tensor([o1['mean_chosen_logits'], o2['mean_chosen_logits'], o3['mean_chosen_logits']], 
#                                                           device=self.accelerator.device)
#                                          ).detach().mean().item(),
#             f"{prefix}logits/rejected":   self.accelerator.gather_for_metrics(
#                                              torch.tensor([o1['mean_rejected_logits'], o2['mean_rejected_logits'], o3['mean_rejected_logits']],
#                                                           device=self.accelerator.device)
#                                          ).detach().mean().item(),
#         }

#         return total_loss, metrics

    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        B = batch["prompt_input_ids"].size(0)

        # 1) prompt 반복 3번
        big_prompt_ids   = torch.cat([batch["prompt_input_ids"]]*3, dim=0) # B x length
        big_prompt_mask  = torch.cat([batch["prompt_attention_mask"]]*3, dim=0) # B x length

        # 2) chosen vs hard vs chosen
        big_chosen_ids   = torch.cat([
            batch["chosen_input_ids"], 
            batch["rejected_hard_input_ids"], 
            batch["chosen_input_ids"]
        ], dim=0)  # B*3 x length
        big_chosen_mask  = torch.cat([
            batch["chosen_attention_mask"], 
            batch["rejected_hard_attention_mask"], 
            batch["chosen_attention_mask"]
        ], dim=0)

        # 3) hard vs easy vs easy
        big_rejected_ids = torch.cat([
            batch["rejected_hard_input_ids"], 
            batch["rejected_easy_input_ids"], 
            batch["rejected_easy_input_ids"]
        ], dim=0)
        big_rejected_mask= torch.cat([
            batch["rejected_hard_attention_mask"], 
            batch["rejected_easy_attention_mask"], 
            batch["rejected_easy_attention_mask"]
        ], dim=0)

        # 4) single forward
        big_batch = {
            "prompt_input_ids":          big_prompt_ids, # B x lengt
            "prompt_attention_mask":     big_prompt_mask,
            "chosen_input_ids":          big_chosen_ids,
            "chosen_attention_mask":     big_chosen_mask,
            "rejected_input_ids":        big_rejected_ids,
            "rejected_attention_mask":   big_rejected_mask,
        }
        out = self.concatenated_forward(model, big_batch)
        # out["chosen_logps"], out["rejected_logps"] are of shape (3*B,)

        # 5) single ref log‐prob pass
        ref_chosen, ref_rejected = self.compute_ref_log_probs(big_batch)
        # both are (3*B,)

        # 6) single DPO loss
        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            out["chosen_logps"], out["rejected_logps"], ref_chosen, ref_rejected
        )
        total_loss = losses.mean()  # <-- 한 번만 .mean()

        # 7) metrics: 원래처럼 gather & split
        chosen_rewards = self.accelerator.gather_for_metrics(chosen_rewards).view(3, -1) #B)
        rejected_rewards = self.accelerator.gather_for_metrics(rejected_rewards).view(3, -1) #B)
        accuracies = (chosen_rewards > rejected_rewards).float().mean(dim=1)  # [acc1, acc2, acc3]

        prefix = f"{train_eval}_"
        metrics = {
            f"{prefix}rewards/chosen":   chosen_rewards.mean().item(),
            f"{prefix}rewards/rejected": rejected_rewards.mean().item(),
            f"{prefix}rewards/accuracies": accuracies.mean().item(),
            f"{prefix}rewards/margins":  (chosen_rewards - rejected_rewards).mean().item(),
            f"{prefix}logps/chosen":     out["chosen_logps"].mean().item(),
            f"{prefix}logps/rejected":   out["rejected_logps"].mean().item(),
            f"{prefix}logits/chosen":    out["mean_chosen_logits"].mean().item(),
            f"{prefix}logits/rejected":  out["mean_rejected_logits"].mean().item(),
        }

        return total_loss, metrics
    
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
            ]