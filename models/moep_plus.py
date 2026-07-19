import math
from dataclasses import dataclass
from typing import Optional, Tuple, List, Union 

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PreTrainedModel, PretrainedConfig
from transformers import AutoConfig, AutoModelForCausalLM, AutoModel


from transformers.modeling_outputs import (
    BaseModelOutput,
    CausalLMOutput,
)


@dataclass
class BaseModelOutputWithAux(BaseModelOutput):
    aux_loss: Optional[torch.Tensor] = None


def create_causal_mask(seq_len: int, device=None, dtype=torch.float32):
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask


def create_sw_mask(seq_len: int, window_size: Optional[int], device=None, dtype=torch.float32):
    if not window_size:
        return None
    i = torch.arange(seq_len, device=device)
    j = torch.arange(seq_len, device=device)
    allowed = (j[None, :] <= i[:, None]) & (j[None, :] >= i[:, None] - (window_size - 1))
    mask = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return mask

class Rotary(torch.nn.Module):
    
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1. / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x, seq_dim=1):
        seq_len = x.shape[seq_dim]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(x.shape[seq_dim], device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum('i,j->ij', t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self.cos_cached = emb.cos()[:, None, None, :]
            self.sin_cached = emb.sin()[:, None, None, :]
        return self.cos_cached, self.sin_cached
        
# rotary pos emb helpers:
def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=x1.ndim - 1) # dim=-1 triggers a bug in torch < 1.8.0

@torch.jit.script
def apply_rotary_pos_emb(q, k, cos, sin):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Linear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, b: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=b)

    def forward(self, x: torch.Tensor):
        return self.linear(x)


class Layer_norm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, b: bool = True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=b)

    def forward(self, x: torch.Tensor):
        return self.layer_norm(x)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dim_out: Optional[int] = None, b: bool = True):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, hidden_dim, bias=b)
        out_dim = in_dim if dim_out is None else dim_out
        self.linear2 = nn.Linear(hidden_dim, out_dim, bias=b)

    @staticmethod
    def gelu_new(x: torch.Tensor):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

    def forward(self, x: torch.Tensor):
        x = self.linear1(x)
        x = self.gelu_new(x)
        x = self.linear2(x)
        return x
    
class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, ffn_multp: float = 8/3, dropout: float = 0.1,bias: bool = True):
        super().__init__()
        d_ff = int(ffn_multp * dim)
        self.dropout = nn.Dropout(dropout)

        # Linear → Split → Gate
        self.w_in = nn.Linear(dim, 2 * d_ff, bias=bias)
        self.w_out = nn.Linear(d_ff, dim, bias=bias)

    def forward(self, x):
        a, b = self.w_in(x).chunk(2, dim=-1)
        gated = F.silu(a) * b
        gated = self.dropout(gated)
        return self.w_out(gated)



class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8, b: bool = True):
        super().__init__()
        self.eps = eps
        # weight är multiplicativ gain
        self.weight = nn.Parameter(torch.ones(dim)) if b else None

    def forward(self, x: torch.Tensor):
        # x: [B, S, D]
        # RMS = sqrt(mean(x^2))

        denom = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        x_norm = x / denom

        if self.weight is not None:
            x_norm = x_norm * self.weight

        return x_norm

class ResidualQKV(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
     
        bias: bool = False,
    ):
        super().__init__()
        h = hidden_dim if hidden_dim is not None else dim // 2

        self.mlp_q = MLP(in_dim=dim,hidden_dim=h)


        self.L_N_q= Layer_norm(dim)
  
        

    def f_q(self, x: torch.Tensor):
        return self.L_N_q(self.mlp_q(self.L_N_q(x)))



    def forward(self, x: torch.Tensor):
     

        q = 0.5*(x + self.f_q(x))

        return q
    


class SelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, attn_dropout: float = 0.1,nonlinear:str = "q"):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.Q = ResidualQKV(dim) if nonlinear == "q" else nn.Linear(dim, dim, bias=True)
        self.K = ResidualQKV(dim) if nonlinear == "k" else nn.Linear(dim, dim, bias=True)
        self.V = ResidualQKV(dim) if nonlinear == "v" else nn.Linear(dim, dim, bias=True)

        self.O = nn.Linear(dim, dim, bias=True)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.rotary = Rotary(self.head_dim)
        self.nonlinear = nonlinear
        assert nonlinear in {"q", "k", "v"}

    def forward(self, x: torch.Tensor, *, causal_mask: Optional[torch.Tensor] = None, key_padding_mask: Optional[torch.Tensor] = None):
        # x: [B,S,D]
        B, S, D = x.shape
        H = self.n_heads
        Dh = self.head_dim
  
        q = self.Q(x).view(B, S, H, Dh).transpose(1, 2)  # [B,H,S,Dh]
        k = self.K(x).view(B, S, H, Dh).transpose(1, 2)
        v = self.V(x).view(B, S, H, Dh).transpose(1, 2)
        # Rotary expects seq dimension first in practice here, so:
        # [B,H,S,Dh] -> [S,B,H,Dh]
        q_rot = q.permute(2, 0, 1, 3)
        k_rot = k.permute(2, 0, 1, 3)

        cos, sin = self.rotary(q_rot, seq_dim=0)
        q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)

        # back to [B,H,S,Dh]
        q = q_rot.permute(1, 2, 0, 3)
        k = k_rot.permute(1, 2, 0, 3)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)  # [B,H,S,S]
        neg_inf = torch.finfo(attn.dtype).min

        if causal_mask is not None:
            attn = attn + causal_mask[None, None, :, :]

        if key_padding_mask is not None:  # True at PAD keys
            attn = attn.masked_fill(key_padding_mask[:, None, None, :], neg_inf)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)

        if key_padding_mask is not None:
            query_mask = (~key_padding_mask).to(out.dtype).unsqueeze(-1)  # [B,S,1]
            out = out * query_mask

        return self.O(out)


class Layer_Block(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_multp: int, dropout: float = 0.1, attn_dropout: float = 0.1, nonlinear: str = "q", layer_norm_epsilon: float = 1e-5):
        super().__init__()
        self.norm_1 = RMSNorm(dim, eps=layer_norm_epsilon)
        self.norm_2 = RMSNorm(dim, eps=layer_norm_epsilon)
        self.attention = SelfAttention(dim, n_heads, attn_dropout,nonlinear=nonlinear,)
        self.feedforward = SwiGLUMLP(dim,ffn_multp=ffn_multp,dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, *, causal_mask=None, key_padding_mask=None):
        residual = x
        x = self.norm_1(x)
        x = self.attention(x, causal_mask=causal_mask, key_padding_mask=key_padding_mask)
        x = self.dropout1(x)
        x = residual + x

        residual = x
        x = self.norm_2(x)
        x = self.feedforward(x)
        x = self.dropout2(x)
        x = residual + x
        return x



class Top_k_Router(nn.Module):
    def __init__(self, dim: int, n_experts: int, n_null_experts: int, k: int):
        super().__init__()
        self.n_experts = n_experts
        self.n_null_experts = n_null_experts
        self.n_experts_total = n_experts + n_null_experts
        self.k = k
        self.router = Linear(dim, self.n_experts_total)

    def forward(self, x: torch.Tensor):
        # x: [T, D] (Tokens, Dimension)
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        
        topk_prob, topk_idx = torch.topk(probs, k=self.k, dim=-1)
        
        n_true = self.n_experts
        T, E_total = probs.size()

        is_true_expert = topk_idx < n_true
        true_expert_probs = topk_prob * is_true_expert.float()
        
        denom = true_expert_probs.sum(dim=-1, keepdim=True) + 1e-9
        topk_prob_renorm = true_expert_probs / denom
        

        p_mean_total = probs.mean(dim=0) 


        one_hot_total = F.one_hot(topk_idx, num_classes=E_total).sum(dim=1) # [T, n+m]
        f_mean_total = one_hot_total.float().mean(dim=0) / float(self.k) 

        f_hat_true = f_mean_total[:n_true] 
        
        if self.n_null_experts > 0:
            
            n_null = self.n_null_experts
            f_mean_null_experts = f_mean_total[n_true:] 
            
            f_mean_null_avg = f_mean_null_experts.sum() / float(n_null)
            
            f_hat_null = torch.full((n_null,), f_mean_null_avg, device=x.device)
            
            f_hat_total = torch.cat([f_hat_true, f_hat_null]) 
        else:
            f_hat_total = f_mean_total


        aux_loss = E_total* (p_mean_total * f_hat_total).sum() 

        return topk_idx, topk_prob_renorm, aux_loss

class DimProjectBlock(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        bias: bool = False,
    ):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.proj = nn.Linear(dim_in, dim_out, bias=bias)

    def forward(self, x: torch.Tensor):
        # x: [B, S, D]
        return self.proj(x)



class ParallelLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_blocks: int, n_null_blocks: int, k: int, ffn_multp: int, dropout: float = 0.1, attn_dropout: float = 0.1, layer_norm_epsilon: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.n_blocks = n_blocks
        self.n_null_blocks = n_null_blocks
        self.total_blocks = n_blocks+n_null_blocks
        modes = ["q", "k", "v"]

        self.blocks = nn.ModuleList([
            Layer_Block(
                dim,
                n_heads,
                ffn_multp,
                dropout,
                attn_dropout,
                nonlinear=modes[i % 3],
                layer_norm_epsilon=layer_norm_epsilon,
            )
            for i in range(n_blocks)
        ])
        self.router = Top_k_Router(dim, self.n_blocks,self.n_null_blocks, k)

    def forward(self, x: torch.Tensor, *, causal_mask=None, key_padding_mask=None):
        B, S, D = x.shape
        T = B * S
        outs = [blk(x, causal_mask=causal_mask, key_padding_mask=key_padding_mask) for blk in self.blocks]
        null_outs = [torch.zeros_like(x)] * self.n_null_blocks
        outs = outs + null_outs
        Y = torch.stack([y.view(T, D) for y in outs], dim=1)  # [T, n_blocks, D]

        x_flat = x.view(T, D)
        topk_idx, topk_prob, aux_loss = self.router(x_flat)  # [T,k], [T,k]

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, D)  # [T,k,D]
        Y_topk = torch.gather(Y, dim=1, index=gather_idx)      # [T,k,D]
        y_flat = (Y_topk * topk_prob.unsqueeze(-1)).sum(dim=1) # [T,D]

        return y_flat.view(B, S, D), aux_loss


class MoEPLMConfig(PretrainedConfig):
    model_type = "moep_lm"

    def __init__(
        self,
        vocab_size: int = 16384,
        bos_token_id = 1,
        eos_token_id = 2,
        pad_token_id = 3,
        mask_token_id = 4,
        max_position_embeddings: int = 1024,
        n_layers: int = 12,
        ffn_multp: int = 4,
        dim: int = 348,
        n_heads: int = 6,
        # Parallel specifics
        n_parallel_blocks: int = 4,
        parallel_dim: int = 192,
        parallel_n_heads: int = 3,
        parallel_k: int = 2,
        sliding_window: Optional[int] = None,
        # MoE specifics
        n_experts: int = 4,
        n_null_experts: int = 2,
        n_null_parallel = 2,
        moe_k: int = 2,
        # Dropouts / norms
        attn_pdrop: float = 0.1,
        embd_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        layer_norm_epsilon: float = 1e-5,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        # Special tokens
        self.mask_token_id = mask_token_id

        # Core dims
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.n_layers = n_layers
        self.ffn_multp = ffn_multp
        self.dim = dim
        self.n_heads = n_heads

        # Parallel specifics
        self.n_parallel_blocks = n_parallel_blocks
        self.parallel_dim = parallel_dim
        self.parallel_n_heads = parallel_n_heads
        self.parallel_k = parallel_k
        self.sliding_window = sliding_window

        # MoE specifics
        self.n_experts = n_experts
        self.n_null_experts = n_null_experts
        self.n_null_parallel = n_null_parallel

        self.moe_k = moe_k

        # Dropouts / norms
        self.attn_pdrop = attn_pdrop
        self.embd_pdrop = embd_pdrop
        self.resid_pdrop = resid_pdrop
        self.layer_norm_epsilon = layer_norm_epsilon

        # Tying
        self.tie_word_embeddings = tie_word_embeddings

class MoEPModel(PreTrainedModel):
    config_class = MoEPLMConfig
    base_model_prefix = "model"

    def __init__(self, config: MoEPLMConfig):
        super().__init__(config)
        self.config = config

        # --- embeddings ---
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim, padding_idx=config.pad_token_id)
        #self.embed_positions = nn.Embedding(config.max_position_embeddings, config.dim)
        self.embd_dropout = nn.Dropout(config.embd_pdrop)

    
        self.layers = nn.ModuleList()

        # Large Layer
        self.layers.append(Layer_Block(config.dim,
                                       config.n_heads,
                                       config.ffn_multp,
                                       dropout=config.resid_pdrop,
                                       attn_dropout=config.attn_pdrop,
                                       nonlinear="q",
                                       layer_norm_epsilon=config.layer_norm_epsilon,
                                       ))

        # MoE Linear shrink 
        # EFTER
        self.layers.append(DimProjectBlock(
            dim_in=config.dim,
            dim_out=config.parallel_dim,
        ))

        # Parallel Layers
        for _ in range(config.n_layers - 2):
            self.layers.append(ParallelLayer(dim=config.parallel_dim,
                                             n_heads=config.parallel_n_heads,
                                             n_blocks=config.n_parallel_blocks,
                                             n_null_blocks=config.n_null_parallel,
                                             k=config.parallel_k,
                                             ffn_multp=config.ffn_multp,
                                             dropout=config.resid_pdrop,
                                             attn_dropout=config.attn_pdrop,
                                             layer_norm_epsilon=config.layer_norm_epsilon))

        # MoE Linear GROW

        self.layers.append(DimProjectBlock(
            dim_in=config.parallel_dim,
            dim_out=config.dim,
        ))
        
        # Large Layer
        self.layers.append(Layer_Block(config.dim,
                                       config.n_heads,
                                       config.ffn_multp,
                                       dropout=config.resid_pdrop,
                                       attn_dropout=config.attn_pdrop,
                                       nonlinear="k",
                                       layer_norm_epsilon=config.layer_norm_epsilon,
                                       ))

        self.norm = RMSNorm(config.dim, eps=config.layer_norm_epsilon)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, new_embeddings):
        self.embed_tokens = new_embeddings

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        return_aux: Optional[bool] = False,
        return_aux_dict: Optional[bool] = False,
        **unused,
    ) -> Union[BaseModelOutputWithAux, BaseModelOutput, Tuple]:

        device = input_ids.device
        B, S = input_ids.shape

        key_padding = input_ids.eq(self.config.pad_token_id) if attention_mask is None else (attention_mask == 0)

        # embeddings
        x = self.embed_tokens(input_ids)

        mask_dtype = x.dtype
        causal = create_causal_mask(S, device=device, dtype=mask_dtype)
        sw = create_sw_mask(S, self.config.sliding_window, device=device, dtype=mask_dtype)
        sw_mask = causal if sw is None else torch.minimum(causal, sw)

        
        #pos = torch.arange(S, device=device)    
        #pos = pos.unsqueeze(0).expand(B, S)
        #x = x + self.embed_positions(pos)
        x = self.embd_dropout(x)

        aux_total = None


        # First large
        x = self.layers[0](x, causal_mask=causal, key_padding_mask=key_padding)

        # MoE shrink
        x = self.layers[1](x)
 

        idx = 2
        for i in range(self.config.n_layers - 2):
            use_sw = (self.config.sliding_window is not None) and (i % 2 == 1)
            mask = sw_mask if use_sw else causal
            x, aux = self.layers[idx](x, causal_mask=mask, key_padding_mask=key_padding)
            if aux_total is None:
                aux_total = aux
            else:
                aux_total = aux_total + aux
            idx += 1

        # MoE grow
        x= self.layers[idx](x)

            
        idx += 1

        # Second large
        x = self.layers[idx](x, causal_mask=causal, key_padding_mask=key_padding)

        last_hidden = self.norm(x)

        if not return_dict:
            return (last_hidden, aux_total) if return_aux else (last_hidden,)

        if return_aux_dict:
            return BaseModelOutputWithAux(
                last_hidden_state=last_hidden,
                hidden_states=None,
                attentions=None,
                aux_loss=aux_total,
            )
        else:
            return BaseModelOutput(
                last_hidden_state=last_hidden,
                hidden_states=None,
                attentions=None,
            )


class MoEPForCausalLM(PreTrainedModel):
    config_class = MoEPLMConfig
    base_model_prefix = "model"

    def __init__(self, config: MoEPLMConfig):
        super().__init__(config)
        self.config = config
        self.model = MoEPModel(config)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings):
        self.model.set_input_embeddings(new_embeddings)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
            
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        return_dict: bool = True,
        return_aux: Optional[bool] = False,
        aux_loss_weight: Optional[float] = 0.2,
        **unused,
    ) -> Union[CausalLMOutput, Tuple]:
    
        if return_aux:
            base_out = self.model(input_ids=input_ids, 
                                  attention_mask=attention_mask, 
                                  return_aux_dict=True,
                                  return_aux=True)
        else: 
            base_out = self.model(input_ids=input_ids, 
                                  attention_mask=attention_mask)
    
        logits = self.lm_head(base_out.last_hidden_state).float()

        loss = None
        
        if labels is not None:
            
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            pad_id = self.config.pad_token_id
            if pad_id is not None:
                shift_labels = shift_labels.masked_fill(shift_labels == pad_id, -100)

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

            
            aux = getattr(base_out, "aux_loss", None)
            if aux is not None:
                loss = loss + aux_loss_weight * aux

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return CausalLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=base_out.hidden_states,
            attentions=base_out.attentions,
        )

AutoConfig.register("moep_lm", MoEPLMConfig)
AutoModelForCausalLM.register(MoEPLMConfig, MoEPForCausalLM)
AutoModel.register(MoEPLMConfig, MoEPModel)