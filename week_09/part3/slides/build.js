// Week 9 Part 3 deck: node build.js  (reads ../results/*.json)
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const R = (f) => JSON.parse(fs.readFileSync(path.join(__dirname, "..", "results", f), "utf8"));
const scores = R("part3_scores.json").concat(R("part3_scores_frozenlake.json"));
const wsp = R("wsp_report.json");
const wspMetrics = R("wsp_metrics.json");
const wc = R("weightcode_scan_reuse.json");

const INK = "1B2430", PAPER = "FFFFFF", MIST = "EEF1F4", AMBER = "E8A33D", RUST = "B5482E", SLATE = "5B6B7C", TEAL = "2F7A78";
const HEAD = "Cambria", BODY = "Calibri", CODE = "Courier New";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "Week 9 Part 3: weight-space programming";

function title(slide, text, sub) {
  slide.addText(text, { x: 0.5, y: 0.3, w: 12.3, h: 0.75, fontFace: HEAD, fontSize: 34, bold: true, color: INK, margin: 0 });
  if (sub) slide.addText(sub, { x: 0.5, y: 1.05, w: 12.3, h: 0.4, fontFace: BODY, fontSize: 15, color: SLATE, italic: true, margin: 0 });
}
const fmt = (v, d = 2) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(d));

// ---------------------------------------------------------------- slide 1: results table
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  title(s, "Claude as Astra: one-shot weights vs. PPO", "Experiment 5 replicated on the Week 5/7 environments, same 64-64 tanh actor, zero-initialised, no training or rollouts");
  const envs = ["CliffWalking-v1", "Taxi-v4", "CartPole-v1", "MountainCar-v0", "Acrobot-v1", "FrozenLake8x8-v1"];
  const hdr = (t) => ({ text: t, options: { bold: true, color: PAPER, fill: { color: INK }, fontFace: BODY, fontSize: 14, align: "center", valign: "middle" } });
  const rows = [[hdr("Environment"), hdr("PPO seed 7"), hdr("PPO seed 17"), hdr("PPO seed 27"), hdr("Claude weight program"), hdr("Winner")]];
  for (const env of envs) {
    const ppo = [7, 17, 27].map((sd) => scores.find((r) => r.env === env && r.policy === `PPO seed ${sd}`).mean_return);
    const me = scores.find((r) => r.env === env && r.policy.startsWith("Weight-space")).mean_return;
    const win = me > Math.max(...ppo);
    const sixth = env === "FrozenLake8x8-v1";
    const base = { fontFace: BODY, fontSize: 14, align: "center", valign: "middle", color: INK, fill: { color: sixth ? "FBEFE6" : PAPER } };
    rows.push([
      { text: sixth ? `${env}  (6th)` : env, options: { ...base, align: "left", bold: true } },
      ...ppo.map((v) => ({ text: fmt(v), options: { ...base } })),
      { text: fmt(me), options: { ...base, bold: true, color: win ? TEAL : RUST } },
      { text: win ? "Claude" : "PPO", options: { ...base, bold: true, color: win ? TEAL : RUST } },
    ]);
  }
  s.addTable(rows, { x: 0.5, y: 1.7, w: 8.6, colW: [2.3, 1.15, 1.15, 1.15, 1.6, 1.25], rowH: 0.52, border: { type: "solid", pt: 0.75, color: "C9D1DA" } });
  s.addText("Mean return over 1,000 episodes, actions sampled from the softmax, 200-step cap, reset seeds 0-999 for every policy. PPO = Week 7 code and seeds, retrained (500 episodes; 20,000 for FrozenLake).",
    { x: 0.5, y: 5.5, w: 8.6, h: 0.75, fontFace: BODY, fontSize: 12, color: SLATE, margin: 0 });

  // callouts
  const card = (y, big, small, color, size = 40) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.6, y, w: 3.25, h: 1.95, fill: { color: MIST }, line: { color: MIST }, rectRadius: 0.12 });
    s.addText(big, { x: 9.8, y: y + 0.15, w: 2.9, h: 0.8, fontFace: HEAD, fontSize: size, bold: true, color, margin: 0 });
    s.addText(small, { x: 9.8, y: y + 0.95, w: 2.9, h: 0.9, fontFace: BODY, fontSize: 13, color: INK, margin: 0, valign: "top" });
  };
  card(1.7, "5 / 5", "Claude beats every PPO seed on all five Week 5/7 tasks (PPO never solves MountainCar or Acrobot in 500 episodes).", TEAL);
  card(3.85, "0.10 vs 0.85", "FrozenLake 8x8 (slippery): a one-step look-ahead program falls into holes; optimum is 0.91 and needs value iteration.", RUST, 28);
  s.addNotes("Claude stands in for GPT-6 Astra: it wrote the weights from the environment rules, one shot, scored once. Table weights for CliffWalking/Taxi/FrozenLake were expanded state by state from a hand-written rule; the control tasks use a single threshold unit. FrozenLake is the sixth environment where the one-shot program loses to PPO, like Astra's Seaquest.");
}

// ---------------------------------------------------------------- slide 2: WSP as an RL environment
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  title(s, "Weight-space programming as an RL environment", "One episode = one task; the LLM's whole answer is the action; the simulator returns the reward");
  const box = (x, y, w, h, head, body, fill, color = INK) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.1 });
    s.addText([{ text: head, options: { bold: true, fontSize: 15, breakLine: true } }, { text: body, options: { fontSize: 12 } }],
      { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16, fontFace: BODY, color, valign: "top", margin: 0 });
  };
  const arrow = (x1, y1, x2, y2, label) => {
    s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
      flipH: x2 < x1, flipV: y2 < y1, line: { color: SLATE, width: 2, endArrowType: "triangle" } });
    if (label) s.addText(label, { x: Math.min(x1, x2) - 0.2, y: Math.min(y1, y2) - 0.42, w: Math.abs(x2 - x1) + 0.4, h: 0.35, fontFace: BODY, fontSize: 11, color: SLATE, align: "center", margin: 0 });
  };
  // top row
  box(0.5, 1.8, 2.6, 1.7, "Task sampler", "2,048 train tasks: grid worlds 4x4-7x7, CartPole / MountainCar physics, permuted inputs. 70 held-out eval tasks.", MIST);
  box(3.6, 1.8, 2.9, 1.7, "State s0 = prompt", "rules + dynamics, observation encoding, action meanings, blank D-H-H-A tanh MLP (all zeros)", MIST);
  box(7.0, 1.8, 2.7, 1.7, "Policy  πθ", "Qwen2.5-7B-Instruct + LoRA (r 16), value head; reference = adapter off", INK, PAPER);
  box(10.2, 1.8, 2.65, 1.7, "Action = program", "every token is an action:\n<weights>\nL1[0,{3,7}]=3\nL3[1,0]=20 ...", MIST);
  arrow(3.1, 2.65, 3.6, 2.65);
  arrow(6.5, 2.65, 7.0, 2.65);
  arrow(9.7, 2.65, 10.2, 2.65);
  // bottom row (right to left)
  box(10.2, 4.3, 2.65, 1.6, "Parser (no exec)", "DSL -> weight tensors; bad lines counted; |w| <= 1000", MIST);
  box(6.6, 4.3, 3.1, 1.6, "Simulator", "the edited MLP plays K episodes (16 train, 100 eval), actions sampled from softmax", MIST);
  box(3.0, 4.3, 3.1, 1.6, "Reward (terminal)", "r = clip((R - R_blank)/(R_ref - R_blank)) - 0.5 x bad-line share - 0.1 if unclosed;  -1 if no block", AMBER);
  box(0.5, 4.3, 2.0, 1.6, "PPO update", "token-level GAE, KL to reference, clipped loss", INK, PAPER);
  arrow(11.52, 3.5, 11.52, 4.3);
  arrow(10.2, 5.1, 9.7, 5.1);
  arrow(6.6, 5.1, 6.1, 5.1);
  arrow(3.0, 5.1, 2.5, 5.1);
  arrow(1.5, 4.3, 7.6, 3.5);
  s.addText("Episode ends after one program (contextual bandit at program level). R_ref = value-iteration optimum for grid worlds, 200 / -110 / -80 / -13 / 8 for CartPole / MountainCar / Acrobot / CliffWalking / Taxi.",
    { x: 0.5, y: 6.25, w: 12.3, h: 0.6, fontFace: BODY, fontSize: 12, color: SLATE, margin: 0 });
  s.addNotes("The environment is wsp_env.py. The prompt documents a sparse DSL; the program is parsed, never executed, so the reward cannot be hacked by code. Held-out evaluation: the six Part 3 environments (Acrobot and Taxi are unseen families), 8x8 grid worlds and physics outside the training ranges.");
}

// ---------------------------------------------------------------- slide 3: trainer pseudo-code
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  title(s, "Trainer: PPO with LoRA on Qwen2.5-7B", "wsp_trainer.py; one full step completed on one B200");
  const code = [
    "policy = LoRA(Qwen2.5-7B-Instruct, r=16, all proj)  + value_head",
    "ref    = policy with adapter disabled",
    "for step in 1..N:",
    "  tasks    = sample(train_set, 8)",
    "  programs = policy.generate(prompt(t), T=1.0) x 4 per task",
    "  r_task   = [wsp_env.score(t, p, K=16) for t, p]   # parse+play",
    "  logp_old, V = policy.forward(programs)      # no grad",
    "  logp_ref    = ref.forward(programs)",
    "  r_t  = -beta * (logp_old - logp_ref);  r_T += r_task",
    "  A, G = GAE(r, V, gamma=1, lambda=0.95);  A = whiten(A)",
    "  for epoch in 1..2, minibatch of 8:",
    "    ratio = exp(logp - logp_old)",
    "    L_pi  = max(-A*ratio, -A*clip(ratio, 0.8, 1.2))",
    "    L_V   = 0.5*max((V-G)^2, (V_clip-G)^2)",
    "    step AdamW on mean(L_pi + 0.5 L_V); clip grad 1.0",
    "  save adapter, value head, programs, metrics",
  ].join("\n");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.65, w: 8.1, h: 5.3, fill: { color: INK }, line: { color: INK }, rectRadius: 0.1 });
  s.addText(code, { x: 0.75, y: 1.8, w: 7.7, h: 5.0, fontFace: CODE, fontSize: 12.5, color: "E9EEF3", valign: "top", margin: 0 });

  const h = wspMetrics.history;
  const st = h.find((x) => x.step === 1), before = h.find((x) => x.tag === "step0"), after = h.find((x) => x.tag === "step1");
  const stat = (y, big, small) => {
    s.addText(big, { x: 9.0, y, w: 3.9, h: 0.6, fontFace: HEAD, fontSize: 28, bold: true, color: TEAL, margin: 0 });
    s.addText(small, { x: 9.0, y: y + 0.6, w: 3.9, h: 0.5, fontFace: BODY, fontSize: 12.5, color: INK, margin: 0, valign: "top" });
  };
  stat(1.65, `${st.seconds_total.toFixed(0)} s`, `one step: 32 programs (${st.mean_response_tokens.toFixed(0)} tokens avg), generation ${st.seconds_generate.toFixed(0)} s, simulator ${st.seconds_env.toFixed(0)} s`);
  stat(2.95, `${fmt(st.task_reward_mean)}`, `mean training reward; ${(100 * st.format_ok).toFixed(0)}% wrote a <weights> block; clip fraction ${st.clip_frac.toFixed(3)}`);
  stat(4.25, `${fmt(before.mean_reward)} -> ${fmt(after.mean_reward)}`, `held-out reward before/after the step (70 tasks, greedy); format ${(100 * before.format_ok).toFixed(0)}% -> ${(100 * after.format_ok).toFixed(0)}%`);
  s.addText("The base model cannot yet write working weights: with fences and comments accepted, its programs still score below the blank network on average. One step is a pipeline check, not training.",
    { x: 9.0, y: 5.6, w: 3.9, h: 1.3, fontFace: BODY, fontSize: 12, italic: true, color: SLATE, margin: 0, valign: "top" });
  s.addNotes("Datasets: data/wsp_train.jsonl (2,048 tasks) and data/wsp_eval.jsonl (6 named Part 3 envs + 64 held-out procedural tasks). Hyperparameters: lr 1e-5 LoRA, 1e-4 value head, beta 0.02, 2 PPO epochs. Lenient re-score is a diagnostic only.");
}

// ---------------------------------------------------------------- slide 4: WeightCode extra credit
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  title(s, "Extra credit: WeightCode on SCAN, CPU only", "A weight program installs 'jump' compositions into a SCAN transformer: no gradients, no GPU");
  const paper = wc.networks[0];
  s.addText([
    { text: "Setup", options: { bold: true, fontSize: 16, breakLine: true } },
    { text: "Transformer (803,975 weights) trained on SCAN add-primitive split: 'jump' only seen alone.", options: { bullet: true, breakLine: true } },
    { text: "Program (written by the frozen LLM in the paper): move jump's embedding to the centroid of walk/look/run; add an I_JUMP head row = mean of their rows + bias.", options: { bullet: true, breakLine: true } },
    { text: "Replication 1: reran the published program on the published network (weightcode reproduce scan): bit-identical edited network.", options: { bullet: true, breakLine: true } },
    { text: "Replication 2: trained new networks on CPU with the repo's recipe (seeds 100, 101, 102) and reused the program unchanged.", options: { bullet: true } },
  ], { x: 0.5, y: 1.65, w: 5.6, h: 4.6, fontFace: BODY, fontSize: 13.5, color: INK, valign: "top", margin: 0, paraSpaceAfter: 6 });

  const hdr = (t) => ({ text: t, options: { bold: true, color: PAPER, fill: { color: INK }, fontFace: BODY, fontSize: 12.5, align: "center", valign: "middle" } });
  const rows = [[hdr("Network"), hdr("new 'jump' EM before -> after"), hdr("old EM before -> after"), hdr("weights changed")]];
  const pct = (v, d = 1) => (v === 1 ? "100" : (100 * v).toFixed(d)) + "%";
  for (const n of wc.networks) {
    const label = n.network.startsWith("paper") ? "Paper network (seed 100)" : "Retrained here, " + n.network.split(": ")[1].split(" ")[0].replace("seed", "seed ");
    const o = { fontFace: BODY, fontSize: 12.5, color: INK, align: "center", valign: "middle" };
    rows.push([{ text: label, options: { ...o, align: "left", bold: true } },
      { text: `${pct(n.new.em_base)} -> ${pct(n.new.em_child)}`, options: { ...o, bold: true, color: TEAL } },
      { text: `${pct(n.old.em_base)} -> ${pct(n.old.em_child)}`, options: o },
      { text: String(n.n_changed), options: o }]);
  }
  s.addTable(rows, { x: 6.5, y: 1.7, w: 6.35, colW: [2.15, 1.75, 1.45, 1.0], rowH: 0.5, border: { type: "solid", pt: 0.75, color: "C9D1DA" } });
  s.addText(`Paper: 0.0% -> 99.8%, old unchanged, 257 weights. Reproduced bit for bit: ${pct(paper.new.em_base)} -> ${pct(paper.new.em_child)}, ${paper.n_changed} weights.`,
    { x: 6.5, y: 4.35, w: 6.35, h: 0.5, fontFace: BODY, fontSize: 12.5, color: SLATE, margin: 0, valign: "top" });
  const r = (i) => wc.networks[i].new_slots;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.5, y: 4.95, w: 6.35, h: 1.85, fill: { color: MIST }, line: { color: MIST }, rectRadius: 0.1 });
  s.addText([
    { text: "Reuse works on 1 of 3 new seeds; old commands never break.", options: { bold: true, breakLine: true } },
    { text: `Seed 100 (CPU): jump slots ${pct(r(1).jump_slot_acc, 2)} right, but the centroid embedding breaks structure (other slots ${pct(r(1).other_slot_acc)}).`, options: { bullet: true, breakLine: true } },
    { text: `Seed 101: one outlier margin drags the I_JUMP bias to 2.2, so jump wins only ${pct(r(2).jump_slot_acc)} of jump slots.`, options: { bullet: true } },
  ], { x: 6.7, y: 5.05, w: 5.95, h: 1.65, fontFace: BODY, fontSize: 12.5, color: INK, margin: 0, valign: "top", paraSpaceAfter: 4 });
  s.addText("EM = exact match on the paper's test split (2,568 new, 1,000 old commands). All runs on CPU.",
    { x: 0.5, y: 6.55, w: 5.6, h: 0.4, fontFace: BODY, fontSize: 11, italic: true, color: SLATE, margin: 0 });
  s.addNotes("WeightCode, arXiv 2611.25476, code github.com/Gen-Verse/WeightCode. The reuse runs are new: the paper reports reuse across ViTs, not across SCAN seeds.");
}

pres.writeFile({ fileName: path.join(__dirname, "week09_part3_slides.pptx") }).then((f) => console.log("wrote", f));
