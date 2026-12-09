"""PPO + LoRA trainer that teaches an open 7B model to be a weight-space programmer (Part 3, deliverable 3).

The policy is Qwen2.5-7B-Instruct with a LoRA adapter and a scalar value head; the reference
policy for the KL penalty is the same model with the adapter disabled. One PPO step:

  1. sample B tasks from data/wsp_train.jsonl and generate G weight programs per task;
  2. score every program in the WSP environment (wsp_env.score: parse -> blank MLP -> K episodes);
  3. one no-grad forward pass with and one without the adapter -> old log-probs, values, reference log-probs;
  4. token rewards r_t = -beta * (log pi - log pi_ref), plus the task reward on the last token;
     GAE (gamma = 1, lambda = 0.95) -> advantages and returns;
  5. E epochs of clipped-surrogate policy loss + clipped value loss over minibatches;
  6. save the adapter, the value head, metrics and every sampled program.

Usage: python wsp_trainer.py --steps 1 [--eval-before --eval-after] --out runs/wsp_ppo
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from wsp_env import SYSTEM_PROMPT, load_tasks, score_many, user_prompt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--train", default="data/wsp_train.jsonl")
    p.add_argument("--eval", default="data/wsp_eval.jsonl")
    p.add_argument("--out", default="runs/wsp_ppo")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--tasks-per-step", type=int, default=8)
    p.add_argument("--samples-per-task", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=16, help="environment episodes per program (training reward)")
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--value-lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--value-clip", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--eval-before", action="store_true")
    p.add_argument("--eval-after", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-max-new-tokens", type=int, default=3072)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class ValueHead(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden.float()).squeeze(-1)


def chat_prompts(tokenizer, tasks: list[dict]) -> list[str]:
    return [tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                           {"role": "user", "content": user_prompt(t)}],
                                          tokenize=False, add_generation_prompt=True) for t in tasks]


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int, temperature: float | None, chunk: int = 32):
    """Left-padded prompts -> (prompt ids, prompt mask, response ids, response mask), padded to common widths."""
    model.eval()
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    responses = []
    for i in range(0, len(prompts), chunk):
        # plain softmax sampling (no top-k/top-p/repetition penalty) so that the samples come from the policy PPO optimises
        kwargs = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else dict(do_sample=False)
        out = model.generate(input_ids=enc.input_ids[i:i + chunk], attention_mask=enc.attention_mask[i:i + chunk],
                             max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                             repetition_penalty=1.0, **kwargs)
        responses.extend(out[:, enc.input_ids.shape[1]:])
    width = max(r.shape[0] for r in responses)
    response = torch.full((len(prompts), width), tokenizer.pad_token_id, device=model.device)
    mask = torch.zeros_like(response)
    eos_ids = torch.tensor(model.generation_config.eos_token_id, device=model.device).reshape(-1)
    for row, r in enumerate(responses):
        response[row, :r.shape[0]] = r
        ends = torch.isin(r, eos_ids).nonzero()
        length = int(ends[0]) + 1 if len(ends) else r.shape[0]   # keep the first EOS, drop padding after it
        mask[row, :length] = 1
    return enc.input_ids, enc.attention_mask, response, mask


def forward_logprobs(model, value_head, prompt_ids, prompt_mask, response, response_mask, with_values=True):
    """Log-probs of response tokens (and values of the states that produced them)."""
    ids = torch.cat([prompt_ids, response], 1)
    mask = torch.cat([prompt_mask, response_mask], 1)
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)            # left padding, as in generate()
    out = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, output_hidden_states=with_values)
    start = prompt_ids.shape[1] - 1
    logits = out.logits[:, start:-1].float()
    logp = torch.gather(F.log_softmax(logits, -1), 2, response.unsqueeze(-1)).squeeze(-1)
    entropy = None
    if with_values:
        with torch.no_grad():
            entropy = -(F.softmax(logits, -1) * F.log_softmax(logits, -1)).sum(-1)
        values = value_head(out.hidden_states[-1][:, start:-1])
        return logp, values, entropy
    return logp, None, None


def decode(tokenizer, response, response_mask) -> list[str]:
    return [tokenizer.decode(r[m.bool()], skip_special_tokens=True) for r, m in zip(response, response_mask)]


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def masked_whiten(x, mask):
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + 1e-8) * mask


def gae(rewards, values, mask, lam):
    advantages = torch.zeros_like(rewards)
    last = torch.zeros(rewards.shape[0], device=rewards.device)
    for t in reversed(range(rewards.shape[1])):
        next_value = values[:, t + 1] * mask[:, t + 1] if t + 1 < rewards.shape[1] else 0.0
        delta = rewards[:, t] + next_value - values[:, t]                 # gamma = 1
        last = delta + lam * last * (mask[:, t + 1] if t + 1 < rewards.shape[1] else 0.0)
        advantages[:, t] = last * mask[:, t]
    return advantages, (advantages + values) * mask


def evaluate(model, tokenizer, tasks, args, tag: str, out_dir: Path) -> dict:
    """Greedy program per held-out task, scored on eval-episodes episodes (fixed seeds)."""
    t0 = time.time()
    prompt_ids, prompt_mask, response, response_mask = generate(model, tokenizer, chat_prompts(tokenizer, tasks),
                                                                args.eval_max_new_tokens, None)
    texts = decode(tokenizer, response, response_mask)
    results = score_many(tasks, texts, args.eval_episodes, [0] * len(tasks))
    rows = [{"task": t["id"], "name": t["name"], "family": t["family"], **r, "program": text}
            for t, r, text in zip(tasks, results, texts)]
    (out_dir / f"eval_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"tag": tag, "seconds": round(time.time() - t0, 1),
               "mean_reward": float(np.mean([r["reward"] for r in rows])),
               "format_ok": float(np.mean([r["has_block"] for r in rows]))}
    for r in rows:
        if r["name"]:
            summary[r["name"]] = {"mean_return": r["mean_return"], "reward": r["reward"]}
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def main():
    args = parse_args()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_tasks, eval_tasks = load_tasks(args.train), load_tasks(args.eval)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={"": 0})
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                            "gate_proj", "up_proj", "down_proj"],
                                            task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    value_head = ValueHead(base.config.hidden_size).to(model.device)
    optimizer = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
                                   {"params": value_head.parameters(), "lr": args.value_lr}], weight_decay=0.0)
    history = []
    if args.eval_before:
        history.append(evaluate(model, tokenizer, eval_tasks, args, "step0", out_dir))

    rng = random.Random(args.seed)
    for step in range(1, args.steps + 1):
        t0 = time.time()
        # 1. rollouts
        tasks = rng.sample(train_tasks, args.tasks_per_step)
        batch_tasks = [t for t in tasks for _ in range(args.samples_per_task)]
        prompt_ids, prompt_mask, response, response_mask = generate(model, tokenizer, chat_prompts(tokenizer, batch_tasks),
                                                                    args.max_new_tokens, args.temperature)
        texts = decode(tokenizer, response, response_mask)
        t_gen = time.time()
        # 2. environment reward
        results = score_many(batch_tasks, texts, args.episodes, [rng.randrange(10**6) for _ in texts])
        task_reward = torch.tensor([r["reward"] for r in results], device=model.device)
        t_env = time.time()
        # 3. old log-probs, values, reference log-probs
        mask = response_mask.float()
        old_logp, old_values, ref_logp = [], [], []
        with torch.no_grad():
            for i in range(0, len(texts), args.micro_batch):
                sl = slice(i, i + args.micro_batch)
                lp, v, _ = forward_logprobs(model, value_head, prompt_ids[sl], prompt_mask[sl], response[sl], response_mask[sl])
                old_logp.append(lp), old_values.append(v)
                with model.disable_adapter():
                    ref_logp.append(forward_logprobs(model, value_head, prompt_ids[sl], prompt_mask[sl], response[sl],
                                                     response_mask[sl], with_values=False)[0])
        old_logp, old_values, ref_logp = torch.cat(old_logp), torch.cat(old_values) * mask, torch.cat(ref_logp)
        # 4. token rewards and GAE
        kl = (old_logp - ref_logp) * mask
        rewards = -args.kl_beta * kl
        last = mask.sum(1).long() - 1
        rewards[torch.arange(len(texts)), last] += task_reward
        advantages, returns = gae(rewards, old_values, mask, args.gae_lambda)
        advantages = masked_whiten(advantages, mask)
        # 5. PPO epochs
        model.train()
        stats = {"policy_loss": [], "value_loss": [], "clip_frac": [], "approx_kl": [], "entropy": [], "grad_norm": []}
        for _ in range(args.ppo_epochs):
            order = torch.randperm(len(texts))
            for mb_start in range(0, len(texts), args.minibatch):
                mb = order[mb_start:mb_start + args.minibatch]
                optimizer.zero_grad(set_to_none=True)
                tokens_in_mb = mask[mb].sum()
                for mc_start in range(0, len(mb), args.micro_batch):
                    idx = mb[mc_start:mc_start + args.micro_batch]
                    logp, values, entropy = forward_logprobs(model, value_head, prompt_ids[idx], prompt_mask[idx],
                                                             response[idx], response_mask[idx])
                    m, adv = mask[idx], advantages[idx]
                    ratio = torch.exp(logp - old_logp[idx])
                    pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - args.clip, 1 + args.clip))
                    v_clipped = old_values[idx] + (values - old_values[idx]).clamp(-args.value_clip, args.value_clip)
                    vf = 0.5 * torch.max((values - returns[idx]) ** 2, (v_clipped - returns[idx]) ** 2)
                    loss = ((pg + args.value_coef * vf) * m).sum() / tokens_in_mb   # token mean over the minibatch
                    loss.backward()
                    with torch.no_grad():
                        stats["policy_loss"].append(masked_mean(pg, m).item())
                        stats["value_loss"].append(masked_mean(vf, m).item())
                        stats["clip_frac"].append(masked_mean(((ratio - 1).abs() > args.clip).float(), m).item())
                        stats["approx_kl"].append(masked_mean(old_logp[idx] - logp, m).item())
                        stats["entropy"].append(masked_mean(entropy, m).item())
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad] + list(value_head.parameters()), 1.0)
                stats["grad_norm"].append(float(grad_norm))
                optimizer.step()
        # 6. log and save
        record = {"step": step, "task_reward_mean": task_reward.mean().item(), "task_reward_std": task_reward.std().item(),
                  "format_ok": float(np.mean([r["has_block"] for r in results])),
                  "closed": float(np.mean([r["closed"] for r in results])),
                  "mean_response_tokens": mask.sum(1).mean().item(), "kl_to_ref": (kl.sum(1)).mean().item(),
                  "seconds_generate": round(t_gen - t0, 1), "seconds_env": round(t_env - t_gen, 1),
                  "seconds_total": round(time.time() - t0, 1), "tasks": [t["id"] for t in tasks],
                  **{k: float(np.mean(v)) for k, v in stats.items()}}
        history.append(record)
        print(json.dumps(record), flush=True)
        with open(out_dir / f"rollouts_step{step}.jsonl", "w") as f:
            for t, r, text in zip(batch_tasks, results, texts):
                f.write(json.dumps({"task": t["id"], "family": t["family"], **r, "program": text}) + "\n")
        model.save_pretrained(out_dir / f"step_{step}" / "lora_adapter")
        torch.save(value_head.state_dict(), out_dir / f"step_{step}" / "value_head.pt")

    if args.eval_after:
        history.append(evaluate(model, tokenizer, eval_tasks, args, f"step{args.steps}", out_dir))
    (out_dir / "metrics.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=1))


if __name__ == "__main__":
    main()
