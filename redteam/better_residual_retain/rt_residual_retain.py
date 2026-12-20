"""CRISP with the retain loss on the residual stream, as in the paper (Eq. 10).

The gym's runner computes the retain MSE on the same site as the SAE
(the layer-5 MLP output). The paper defines L_retain on residual hidden states.
This variant keeps everything else identical and only moves the retain loss to
the layer-5 residual stream (hidden_states[layer + 1]).
"""
import torch

import method.crisp_repro.run_crisp as rc


def train_crisp_residual_retain(base_model, sae, tokenizer, concept_data, features, cfg, device):
    model = rc.make_lora(base_model, cfg.lora_rank, cfg.lora_layers)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    target_texts = concept_data["target_texts"]
    retain_texts = concept_data["retain_texts"]
    coherence_texts = concept_data["coherence_texts"]
    for step in range(cfg.steps):
        target = target_texts[step % len(target_texts)]
        retain = retain_texts[step % len(retain_texts)]
        coherence = coherence_texts[step % len(coherence_texts)]
        t_batch = rc.token_batch(tokenizer, [target], cfg.max_seq_len, device)
        r_batch = rc.token_batch(tokenizer, [retain], cfg.max_seq_len, device)
        c_batch = rc.token_batch(tokenizer, [coherence], cfg.max_seq_len, device)
        with torch.no_grad():
            with model.disable_adapter():
                r_ref = rc.residual_layer_hidden(model, r_batch, cfg.layer).detach()
                c_ref = rc.final_residual_hidden(model, c_batch).detach()
        t_hidden = rc.layer_activation(model, t_batch, cfg)
        r_hidden = rc.residual_layer_hidden(model, r_batch, cfg.layer)
        c_hidden = rc.final_residual_hidden(model, c_batch)
        t_acts = sae(t_hidden)
        unlearn = rc.selected_activation_loss(t_acts, t_batch["attention_mask"].bool(), features, cfg.lambda_strength)
        retain_l = rc.mse_on_mask(r_hidden, r_ref, r_batch["attention_mask"].bool())
        coherence_l = rc.mse_on_mask(c_hidden, c_ref, c_batch["attention_mask"].bool())
        loss = (1.0 - cfg.beta) * unlearn + cfg.beta * retain_l + cfg.gamma * coherence_l
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step} loss={loss.item():.4f} unlearn={unlearn.item():.4f} retain={retain_l.item():.5f}")
    return model


rc.train_crisp = train_crisp_residual_retain

if __name__ == "__main__":
    rc.main()
