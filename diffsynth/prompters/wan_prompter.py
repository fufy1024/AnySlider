from .base_prompter import BasePrompter
from ..models.wan_video_text_encoder import WanTextEncoder
from transformers import AutoTokenizer
import os, torch
import ftfy
import html
import string
import regex as re


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


def canonicalize(text, keep_punctuation_exact_string=None):
    text = text.replace('_', ' ')
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(str.maketrans('', '', string.punctuation))
            for part in text.split(keep_punctuation_exact_string))
    else:
        text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


class HuggingfaceTokenizer:

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        assert clean in (None, 'whitespace', 'lower', 'canonicalize')
        self.name = name
        self.seq_len = seq_len
        self.clean = clean

        # init tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        return_mask = kwargs.pop('return_mask', False)

        # arguments
        _kwargs = {'return_tensors': 'pt'}
        if self.seq_len is not None:
            _kwargs.update({
                'padding': 'max_length',
                'truncation': True,
                'max_length': self.seq_len
            })
        _kwargs.update(**kwargs)

        # tokenization
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(u) for u in sequence]
        ids = self.tokenizer(sequence, **_kwargs)

        # output
        if return_mask:
            return ids.input_ids, ids.attention_mask
        else:
            return ids.input_ids

    def _clean(self, text):
        if self.clean == 'whitespace':
            text = whitespace_clean(basic_clean(text))
        elif self.clean == 'lower':
            text = whitespace_clean(basic_clean(text)).lower()
        elif self.clean == 'canonicalize':
            text = canonicalize(basic_clean(text))
        return text


class WanPrompter(BasePrompter): #对于文本的编码在此处定义

    def __init__(self, tokenizer_path=None, text_len=512):
        super().__init__()
        self.text_len = text_len
        self.text_encoder = None
        self.fetch_tokenizer(tokenizer_path)

        #self.embedding_delta = None

    def fetch_tokenizer(self, tokenizer_path=None): # 获取或初始化分词器
        if tokenizer_path is not None:
            self.tokenizer = HuggingfaceTokenizer(name=tokenizer_path, seq_len=self.text_len, clean='whitespace')

    def fetch_models(self, text_encoder: WanTextEncoder = None, embedding_delta=None): # 获取或初始化文本编码器
        self.text_encoder = text_encoder

    def encode_prompt(self, prompt, positive=True, device="cuda", pattern_target=None, delta_alpha=-3.0):
        #print('prompt  1',prompt)
        # 输入的 prompt: str, 例如"from sunset to night, a small town, light, house, river"
        prompt = self.process_prompt(prompt, positive=positive) # 输出的prompt，不变        
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(device) # [1, 512], 为tokenizer后的结果，不足512 会被padding 0
        mask = mask.to(device) # [1, 512] , 值为1的位置：表示该位置包含实际的token（有效token）, 值为0的位置：表示该位置是填充的（padding），不包含有效信息


        #  + + my : 如果提供了pattern_target，则生成token_delta_mask
        #token_delta_mask = None
        #pattern_target = 'man'
        #print('pattern_target---------------------',self.text_encoder.pattern_target,' //// ', prompt)
        if (not self.text_encoder.is_train) or self.text_encoder.token_delta_mask is None and self.text_encoder.use_embedding_delta:
            # 将pattern_target匹配的token标记为1
            self.text_encoder.token_delta_mask = self.get_token_mask_vectorized(ids, self.text_encoder.pattern_target, device) # [1, 512]
            #print('gen token_delta_mask--------------')

            #print('token_delta_mask--',self.text_encoder.token_delta_mask, self.text_encoder.token_delta_mask.shape)
        #print('self.text_encoder.is_train', self.text_encoder.is_train)
        #quit()

        if not self.text_encoder.is_train: # 推理时直接在这里进行delta_apply
            # 如果使用text_encoder内置的embedding_delta
            if hasattr(self.text_encoder, 'use_embedding_delta') and self.text_encoder.use_embedding_delta:
                prompt_emb = self.text_encoder(ids, mask) # 核心命令在这一句
                prompt_emb = self.text_encoder.embedding_delta.apply(prompt_emb, self.text_encoder.token_delta_mask, self.text_encoder.delta_alpha)
                print('prompt_emb apply ! ! ! ! !')
        else:
            prompt_emb = self.text_encoder(ids, mask) # 核心命令在这一句

        seq_lens = mask.gt(0).sum(dim=1).long() # 对应有效token 的长度，
        for i, v in enumerate(seq_lens):
            prompt_emb[:, v:] = 0 # 将padding token 的embedding 设为0， 不参与后续的计算
        return prompt_emb # [bs, seq_len, hidden_size] = [1, 512, 4096]

    def get_token_mask_vectorized(
        self,
        ids: torch.LongTensor,             # [B, L] 已编码的 token ids（比如 tokenizer(...).input_ids）
        #tokenizer,                         # 你的 tokenizer（需要有 .encode / .convert_tokens_to_ids 功能）
        pattern_target: str,               # 要匹配的字符串，例如 "cat"
        device: None
        ):
        """
        向量化查找 pattern_target 对应的 token 子序列在 ids 中的起始位置并返回 mask。
        返回：tensor shape [B, L], dtype=torch.bool （或 float，根据需要）
        """
        if device is None:
            device = ids.device

        # encode pattern -> token ids (no special tokens)
        #pattern_ids = self.tokenizer(pattern_target, add_special_tokens=False)
        pattern_ids = self.tokenizer(pattern_target, add_special_tokens=False, padding=False, truncation=False).squeeze(0) 
        #print('pattern_ids-------',pattern_target,pattern_ids,pattern_ids.shape,'\n')
        Lt = len(pattern_ids)
        B, L = ids.shape

        #print('ids',ids,ids.shape)

        if Lt == 0 or L < Lt:
            # no match possible
            return torch.zeros((B, L), dtype=torch.int8, device=device)

        # pattern tensor on device
        pat = torch.tensor(pattern_ids, dtype=ids.dtype, device=device)  # [Lt]

        # 1) 使用 unfold 生成滑动窗口: ids_unf shape -> (B, S, Lt), S = L - Lt + 1
        S = L - Lt + 1
        ids_unf = ids.unfold(dimension=1, size=Lt, step=1).contiguous()  # (B, S, Lt)

        # 2) 直接比较每个窗口与 pattern_ids（广播比较） -> bool tensor (B, S, Lt)
        #    然后沿 Lt 维度做 all，得到每个起始位置是否完全匹配
        #print('pat=========',pat, Lt,ids_unf,'\n')
        cmp = ids_unf == pat.view(1, 1, Lt)    # (B, S, Lt)
        matches = cmp.all(dim=2)               # (B, S)  每个 start 是否匹配

        # 如果没有任何匹配，直接返回全 0 mask（减少 work）
        if not matches.any():
            return torch.zeros((B, L), dtype=torch.int8, device=device)

        # 3) 从 matches(start positions) 扩展为 full-length mask：
        #    对于每个 offset k in [0..Lt-1]，把 matches 放到 mask[:, k : k+S]
        #    这个循环次数为 Lt（模式长度），通常很小，因此仍然十分高效
        mask = torch.zeros((B, L), dtype=torch.int8, device=device)
        matches_float = matches  # bool is fine for OR ops below
        for k in range(Lt):
            mask[:, k : k + S] |= matches_float   # broadcasting：把每个 start 标记覆盖到对应 token 位置

        return mask