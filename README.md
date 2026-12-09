<h1 align="center">AcademiaSD LoRAlab Trainer Studio</h1>

<p align="center">
  <sub><b>LoRA trainer for</b><br>
  <b>Image:</b> Qwen-Image 2.1 · Qwen-Image 2512 / Edit 2511 · Krea 2 · Z-Image · FLUX.1 Dev · FLUX.2 Klein 9B · FLUX.3 Image Klein · Fibo 2.0 · Ideogram 4 · Ideogram 4.6 · MOSS-Image · ERNIE-Image · Ming-Image · Boogu Image Edit 0.1 · MiniMax-H3 Image · Anima · Anima 2.9B · SDXL<br>
  <b>Video:</b> LTX 2.5 · LTX-2.3 · Wan 2.2 T2V-A14B · MiniMax-H3<br>
  <b>Music:</b> YuE2-3B</sub>
</p>

<p align="center">
  <img src="assets/launcher_LoRAlab.jpg" alt="AcademiaSD LoRAlab Trainer Studio" width="900">
</p>

## 📅 Changelog

What was added, newest first. Each entry links to its commit.

**2026-12-09**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Ideogram 4.6 (image and edit LoRAs)** — a trainer for the official **Ideogram 4.6 dev NF4** release: normal LoRAs (image + caption, plain text or Ideogram's JSON with boxes) and **edit LoRAs** from before / after pairs, where the before goes into the transformer as reference tokens, as in the official pipeline. The captioner writes the official `instruction_caption` JSON for edit pairs. Previews without CFG and with the official 12-step schedule, block swap from 8 GB, DoRA with NormFix, FP16 for older GPUs, and the LoRA is saved with ComfyUI's layer names. **No Hugging Face token needed:** it downloads from [AcademiaSD's unchanged copy](https://huggingface.co/AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training) of the official NF4 release, without the license gate; the Ideogram license still applies. ([details](#ideogram-46--image-and-edit-loras)) [`2f5ec5d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/2f5ec5d) [`ac671f6`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/ac671f6)

**2026-12-04**

- **Preview progress in the console, and an ETA that counts the previews** — while a preview is made, one line now shows its progress at each denoising step (`Preview 1/2 | Denoising [████░░] 25/35 | 71%`), so a long preview no longer looks frozen. s/it was already the training step alone, but the ETA left the previews out and fell short with frequent previews: once the first round has been timed, it adds the rounds still to come and says so, `ETA 00:04:15 (incl. previews)`. In every trainer. [`df01e46`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/df01e46) ([#107](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/107))
- **Qwen-Image 2.1: train at the original size** — a new **Resolution** option, **Original size (no resize)**: the dataset images keep their size and are only cropped to Multiple (at most 31 px), in normal and edit LoRAs. **Max Side** changes to **Auto (fits VRAM)**: only images too large to train in your GPU's VRAM are scaled down, and Pre-Cache shows the limit (about 2.1 MP for an edit LoRA and 3.2 MP for a normal one on 16 GB). In an edit pair the before goes up to 1 MP, as when generating, and Pre-Cache encodes large images in tiles. Large images train slower; run Pre-Cache again after choosing it. ([details](#qwen-image-21--image-and-edit-loras)) [`df01e46`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/df01e46) [`2f3d1e2`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/2f3d1e2) ([#107](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/107))

**2026-12-03**

- **Full batches and the same image order after resuming** — with Batch Size above 1, the last batch of a bucket is filled with other images of that bucket instead of training with fewer, never the same image twice in one batch. With a fixed Seed, the order of the images comes from the Seed and the epoch, so a resumed training goes on with exactly the order it would have had without stopping, and two runs with the same Seed train the images in the same order; with Seed -1 it stays random. In the same 17 trainers. By [@Synergyart](https://github.com/Synergyart) [`ae760c6`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/ae760c6) ([#106](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/106), [#102](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/102))
- **Preview Seed apart from the training Seed in every trainer** — a new **Preview Seed** field (-1 = use the Seed) sets the noise of the previews without changing the training, so you can keep comparing previews with the same seed while trying other training seeds, or the other way round. It can be changed while training and applies from the next preview; the training Seed now applies when you resume, as it really did. By [@Synergyart](https://github.com/Synergyart) [`fe9cf78`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/fe9cf78) ([#105](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/105), [#102](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/102))
- **Every image trained once per epoch** — 17 trainers picked a random bucket and then random images inside it, with replacement, so small buckets were trained several times as much as big ones and in short runs some images were never trained. Now each epoch trains every image once, in shuffled batches of one bucket, as Krea 2 and MiniMax-H3 already did: Z-Image, Anima, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Qwen-Image 2.1, Qwen-Image 2512, Fibo 2.0, Ideogram 4, Ming-Image, MOSS-Image, ERNIE-Image, SDXL, Wan 2.2, YuE 2, LTX-2.3 and LTX 2.5. By [@Synergyart](https://github.com/Synergyart) [`276dea0`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/276dea0) ([#104](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/104), [#102](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/102))
- **Seed fixes in Boogu, ERNIE and MiniMax-H3 Image** — Boogu no longer fails to start with Seed -1 (random); ERNIE previews with a fixed seed start from the same noise at every step, as in the other trainers, so you can compare one step with another; and in MiniMax-H3 Image, **Preview Seed -1** now uses the training Seed, as its label says, instead of a different seed at every preview. By [@Synergyart](https://github.com/Synergyart) [`c674739`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c674739) ([#103](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/103))
- **MiniMax-H3 and MiniMax-H3 Image: lighter Pre-Cache** — with text-only prompts the vision tower of the text encoder is no longer loaded, and the audio VAE loads only after the texts and only when the dataset has clips or audio: the text encoder takes 13.0 GB of VRAM instead of 13.9 GB (13.3 GB in MiniMax-H3 Image), with the same cache. Edit LoRAs keep the vision tower. MiniMax-H3 Image previews now decode on the CPU by default when the setting is missing, as in the GUI. By [@Synergyart](https://github.com/Synergyart) ([details](#minimax-h3--video-audio-and-refmods)) [`ffdf9b8`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/ffdf9b8) ([#101](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/101))
- **Ideogram 4 previews with CFG fit in 16 GB** — with the **Auto** profile on a 16 GB card, a CFG preview put the unconditional transformer on the GPU next to the whole training model and reached 15.2 GB, at the edge of the card. Now, when less than 9.5 GB is free, the training's blocks wait in RAM during the preview and the unconditional transformer comes to the GPU block by block, as with the smaller profiles: 11.2 GB at 1024², just as fast. The VAE also goes back to RAM if the decode fails. By [@Synergyart](https://github.com/Synergyart) ([details](#ideogram-4--image-loras)) [`735324e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/735324e) ([#100](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/100))

**2026-12-02**

- **LTX-2.3 Pre-Cache in half the VRAM and time** — the token table of the Gemma 3 text encoder (~1.9 GB) stays in RAM, and the VAE only goes to the GPU after the texts, once the text encoder is gone: the peak drops from 12.3 to 7.3 GB and 14 images take 46 s instead of 91 s, with the same text embeddings. Previews load only the VAE instead of the whole pipeline (4.8 GB of RAM instead of 17.5 GB), and if the VAE runs out of VRAM they retry in BF16 and then in tiles. Also: the Pre-Cache no longer fails to start without a project name. By [@Synergyart](https://github.com/Synergyart) ([details](#ltx-23--character-and-style-loras-for-the-ltx-video-model)) [`67b04fd`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/67b04fd) ([#99](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/99))
- **MOSS-Image Pre-Cache faster on 16 GB** — the token table of the Qwen3.5-9B text encoder (~1.9 GB) stays in RAM, and so does the vision encoder when it is not needed: on a 16 GB card the whole encoder now fits on the GPU for image LoRAs, and the Pre-Cache takes 29 s instead of 68 s (63 s instead of 72 s for edit LoRAs), with the same cache bit for bit. **BF16** no longer fills a 16 GB card: what does not fit runs from RAM, like BF16 CPU Offload. By [@Synergyart](https://github.com/Synergyart) ([details](#moss-image--image-and-edit-loras-for-moss-image-base-and-sft)) [`e35de04`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e35de04) ([#97](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/97))
- **Custom Prompts on the GPU with the memory setting** — the process that encodes the Custom Prompts on the GPU now gets the same PyTorch memory setting as every other process the GUI launches (NVIDIA only). By [@Synergyart](https://github.com/Synergyart) [`88895cb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/88895cb) ([#98](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/98))

**2026-12-01**

- **Wan 2.2 Pre-Cache with less VRAM** — the token table of the UMT5-XXL text encoder (~2 GB) stays in RAM: the encoder takes 8.6 GB instead of 10.6 GB on the GPU (3.8 GB instead of 5.7 GB in NF4, below 14 GB of VRAM), and the Pre-Cache peak drops from 11.7 to 9.6 GB, with the same cache bit for bit. By [@Synergyart](https://github.com/Synergyart) ([details](#wan-22-t2v-a14b--video-and-image-loras-high--low-noise)) [`c30f21d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c30f21d) [`e6ec082`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e6ec082) ([#95](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/95))
- **Ming-Image Pre-Cache without the 17 GB spike** — loading the MLLM reserved 17.1 GB for a moment, more than a 16 GB card has: it now peaks at 11.0 GB for image LoRAs and 12.3 GB for edit LoRAs, and image LoRAs also go faster (74 s instead of 93 s for 14 images), with the same cache bit for bit. The vision encoder waits in RAM when it is not needed. By [@Synergyart](https://github.com/Synergyart) ([details](#ming-image--image-and-edit-loras-for-transparent-designs)) [`5bd9acc`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/5bd9acc) ([#96](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/96))

**2026-11-30**

- **Ming-Image Pre-Cache with less VRAM** — the MLLM no longer computes the vocabulary logits it never uses, and its token table stays in RAM: it takes 10.4 GB instead of 11.6 GB on the GPU and the peak drops by 1.4–2 GB, with the same cache bit for bit. On a 16 GB card it is also faster (76 s instead of 118 s for 14 images). By [@Synergyart](https://github.com/Synergyart) ([details](#ming-image--image-and-edit-loras-for-transparent-designs)) [`d47bbab`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d47bbab) ([#94](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/94))
- **PyTorch memory setting for everything the GUI launches** (NVIDIA only): captions, Pre-Cache and training start with `expandable_segments` and a cache threshold of 80 %. Measured with the 8 GB profiles: the same blocks in VRAM, similar VRAM and equal or faster steps (LTX 2.5 15 % faster, Krea 2 up to 10 %, FLUX.1 and Klein 9B about 4 %). AMD stays as it was, and your own `PYTORCH_CUDA_ALLOC_CONF` is respected. Idea by [@Synergyart](https://github.com/Synergyart) [`482cc56`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/482cc56) ([#94](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/94))

**2026-11-27**

- **Krea 2: FP32 LoRA, balanced buckets and Timestep Sampling** — the LoRA now trains in FP32 while the model computes in BF16/FP16 (in BF16 many small updates of the LoRA were rounded away), with about 0.4 GB more VRAM and 5% slower steps; the file is still exported in BF16. Every image is used once per epoch instead of picking a resolution bucket at random each step. A new **Timestep Sampling** selector (`krea2_shift` by default, as before, plus `logit_normal`, `sigmoid` and `style`) can change while training. By [@Synergyart](https://github.com/Synergyart) ([details](#krea-2--image-loras-for-krea-2-raw-and-turbo)) [`6664668`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/6664668) [`2d5fccd`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/2d5fccd) ([#93](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/93))

**2026-11-26**

- **Settings assistant** — 🪄 Suggest settings in the Training Settings of the image trainers proposes steps, learning rate, rank, warmup, save and preview interval, masked loss and caption type for a character, a style or an object, from the number of images and the model's own defaults ([details](#-settings-assistant)) [`93b5b4f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/93b5b4f)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Dataset analyzer in every trainer** — 🔍 Analyze in the Dataset Manager checks the dataset before training: duplicate, blurry or small images, faces that are missing or look like another person, missing captions or without the trigger, and fixed traits of the person repeated in every caption. The suggested fixes come ticked and **Apply changes** does them (images move to `_removed`, not deleted). 📋 opens the last report again ([details](#-dataset-analyzer)) [`dd36be0`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/dd36be0) [`7c0bb68`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7c0bb68) [`d282fba`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d282fba)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Masked loss in every image trainer** — BiRefNet (MIT, ~0.2 GB) cuts out the subject of every image before training and the loss weighs the subject 1 and the background 0.1 (configurable), so the LoRA learns the person or object and not the backgrounds of the dataset. A sheet with the masks shows above the previews. Turn on **Masked loss (subject)** under the LR Scheduler ([details](#-masked-loss)) [`403da7e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/403da7e) [`3dce7aa`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/3dce7aa)
- The option checkboxes under the LR Scheduler sit in two columns [`a9684eb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a9684eb)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Output preservation in every image trainer** — the LoRA learns the trigger while the class word (*woman*, *man*…) keeps the base model's output, so it does not leak into other people, overcooks less and mixes better with other LoRAs (like ai-toolkit's DOP). Strength 0.5 by default, with a heatmap of where the LoRA still changes the base model, in its own panel and on the Training Chart. Turn on **Output preservation** under the LR Scheduler ([details](#-output-preservation)) [`1ed87b2`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/1ed87b2) [`3c82827`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/3c82827)
- Captioner: **General / Character** caption type next to its prompt. Character writes short captions without the person's fixed traits, so the trigger learns the identity ([details](#caption-type-general--character)) [`34a174f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/34a174f)
- XY grids, the best checkpoint sheet and the heatmaps open in a viewer inside the page instead of a new tab (it failed behind RunPod's proxy), and their panels sit side by side above the previews and fold [`599dbf2`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/599dbf2) [`5bde30d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/5bde30d)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Optimizer selector, with Prodigy** — choose AdamW, AdamW 8-bit, Prodigy or Adafactor above the LR Scheduler. Prodigy finds the learning rate on its own, so you don't have to guess it (use it with 1000 steps or more); AdamW 8-bit and Adafactor use less VRAM. In every trainer except LTX 2.3/2.5, MiniMax-H3 video and Boogu ([details](#optimizer)) [`e9e14cc`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e9e14cc)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Best checkpoint, chosen automatically** — when the training ends, the trainer tests several saved checkpoints with the same prompts and seeds, scores the likeness to the dataset (face likeness for characters, SigLIP for styles and objects), the prompt adherence and the variety between seeds, and copies the recommended one as `<Model>_BEST_LoRA.safetensors`. A table with the scores and a **Send best to Models** button show above the previews. Turn on **Find the best checkpoint** in 2b. Training Previews ([details](#-best-checkpoint)) [`90ee419`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/90ee419)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Final XY grid in every image trainer** — when the training ends, the same image (same prompt and seed) is made with several checkpoints (rows) and LoRA strengths (columns), with the face likeness % on each image. It shows which step and strength to use without going to ComfyUI. Turn on **Final XY grid** in 2b. Training Previews ([details](#-final-xy-grid)) [`fe4871f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/fe4871f)
- Queue: **Pre-cache, then train** now trains in the same trainer window (console, progress and previews; before it opened on another port, which RunPod's proxy does not publish). Start stays disabled and the console says the training is about to start while it waits, and the training is no longer left out when the launcher is slow to register the pre-cache [`e2cef90`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e2cef90) [`f319143`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f319143) [`c294718`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c294718) [`c89890f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c89890f)

**2026-11-25**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Anima 2.9B: anime and illustration LoRAs on the 40-block Anima** — Anima-Base with 12 more blocks (preview v1), trained in NF4 in under 6 GB of VRAM. It has its own card, settings, cache and outputs, and shares the code of the Anima trainer ([details](#anima-29b--anime-and-illustration-loras-on-the-40-block-anima)) [`fedc57b`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/fedc57b)

**2026-11-22**

- **New LR curve on resume**, in every trainer: a checkbox under the LR Scheduler. The LR curve always covered the whole training, so raising Total Steps and resuming continued half-way along the longer curve. With the checkbox, resuming starts a new curve at that step, from the current LR down to its minimum: for example 1000 steps from 4e-4 to 4e-5, then 1000 more from 1e-4 to 1e-5 ([details](#lr-scheduler)) [`dfca123`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/dfca123) ([#88](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/88))
- **Krea 2 from 8 GB of VRAM** — the block swap and **VRAM Profile** of FLUX.1 and Klein 9B. At 1024² Krea 2 peaked at 11.6 GB, enough to spill into Windows shared memory on a 12 GB card and slow down several times; with the 12 GB profile it peaks at 8.0 GB and with the 8 GB one at 4.2 GB, with the same results. A new **Free CUDA cache after each update** checkbox (off by default) hands the unused cached VRAM back to the driver after every optimizer update ([details](#krea-2--image-loras-for-krea-2-raw-and-turbo)) [`c37ae55`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c37ae55) [`52ea284`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/52ea284) ([#89](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/89))
- **LoKr with block swap** keeps the blocks out of VRAM while the model is built: at small VRAM profiles LoKr uploaded the whole model first (Krea 2 ran out of VRAM, FLUX.1 planned 0 of 57 blocks in VRAM). Applies to FLUX.1, FLUX.2 Klein 9B, Fibo 2.0, Ideogram 4, Ming-Image, Wan 2.2 and Krea 2 [`31435cb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/31435cb)

**2026-11-19**

- **FLUX.1 Dev, Fibo 2.0, Ideogram 4, Ming-Image, Wan 2.2, LTX-2.3 and Boogu from 8 GB of VRAM** — the block swap and **VRAM Profile** of Klein 9B, with the same results. Wan 2.2 also trains 480p clips on 8 GB and switches experts more than twice as fast ([details](#flux2-klein-9b--image-and-edit-loras)) [`9e4b126`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/9e4b126) [`16b0258`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/16b0258) [`3e06b88`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/3e06b88) [`8d61581`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/8d61581) [`1a95d86`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/1a95d86) [`c48468b`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c48468b) [`9478139`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/9478139)
- **FLUX.2 Klein 9B from 8 GB of VRAM** — block swap and **VRAM Profile** as in LTX 2.5: edit LoRAs at 1024² peak at 5.8 GB instead of 11.5 GB, with the same results and a few % slower. If a step runs out of VRAM, it moves 2 more blocks to RAM and goes on. In Klein 9B and LTX 2.5 the profile now also counts the VRAM your other apps already use ([details](#flux2-klein-9b--image-and-edit-loras)) [`555de89`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/555de89) [`001624e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/001624e) [`95c6879`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/95c6879)

**2026-11-18**

- **Up to 4 custom prompts per preview round, in every trainer** — **Custom Prompts (0-4)** next to Caption Mode: each round makes one preview per prompt, or one with a random prompt. Prompts changed while training are encoded on CPU and the trainer switches to them (LTX and MiniMax-H3 encode them in Pre-Cache only). In edit trainers with several reference images, **One image per prompt** makes each prompt edit its own image. The preview viewer shows the prompt of each preview ([details](#-custom-prompts-in-the-previews)) [`589c917`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/589c917) ([#87](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/87))

**2026-11-17**

- **LTX 2.5: half the RAM and Block Swap Storage** — video previews no longer crash the training, and blocks can wait in **RAM**, on **Disk** or in **Auto (RAM + Disk)** with a **RAM Limit**, as in MiniMax-H3 ([details](docs/README_LTX25.md#block-swap-storage-ram-disk-or-auto)) [`429e04f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/429e04f) [`d4c206a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d4c206a) [`dc854e9`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/dc854e9) [`c27a2a7`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c27a2a7)
- **LTX 2.5: DoRA with any VRAM Profile**, down to 8 GB ([details](docs/README_LTX25.md#dora)) [`b158852`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b158852) [`42e9f3a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/42e9f3a)
- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **LTX 2.5: image, video, video + audio and edit (IC-LoRA) LoRAs, from 8 GB of VRAM** — images, clips and audio in one dataset, video previews with sound, and LoRAs that load in ComfyUI ([details](#ltx-25--image-video-video--audio-and-edit-loras)) [`bb8d867`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/bb8d867) [`b26c7a9`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b26c7a9) [`79cec3d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/79cec3d) [`c2b3589`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c2b3589) [`c5c3a07`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c5c3a07)
- **Number fields reject meaningless values** — a negative Batch Size or a Grad Accum of 0 made the training fail at the first step. In all trainers, a value below the minimum goes up to it when you leave the field, and an empty one goes back to its initial value. The Pre-Cache and training scripts apply the same limits when they load their settings, so a hand-edited or old json gets them too, with a note in the console [`df7fc19`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/df7fc19)
- New launcher image [`c074d6b`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c074d6b)

**2026-11-16**

- **LTX 2.3 trains LTX-2.3, not LTX-2.5** — the launcher card, this README and the technical notes said it also worked with LTX-2.5. Its LoRAs usually load in LTX-2.5 (same layers and LoRA key names), but it trains the 2.3 weights: LTX-2.5 retrains the transformer and uses Gemma 4 as text encoder instead of Gemma 3 [`725c0fa`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/725c0fa)
- **Precision selector for older GPUs** — RTX 20, Quadro RTX and GTX 16 cards have no BF16 in hardware and trained several times slower with it. 17 trainers get an **Auto / BF16 / FP16** selector, and **Auto** trains in FP16 on those cards and in BF16 on RTX 30 or newer, with the same loss and previews: Krea 2, Qwen-Image 2.1, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Ideogram 4, MOSS-Image, Fibo 2.0, ERNIE-Image, Boogu, Wan 2.2, LTX 2.3, Z-Image, Ming-Image, Anima, SDXL and YuE 2 (in Anima, SDXL and YuE 2 it is called **Compute**, since their **Precision** already chooses NF4 or BF16 for the model). With FP16 the loss is scaled so small gradients are not lost, and the model stays in 4 bits. Where a model overflowed in FP16, the trainer rescales its activations right before the norms that read them, so the result is the same: the attention and MLP in Z-Image and Ming-Image (plus their last MLP layer in FP32), and the whole residual stream in ERNIE-Image, Anima and FLUX.3 Image Klein. Qwen-Image 2512 and MiniMax-H3 Image keep training in BF16. Also: LTX 2.3 no longer fails to start without a project name [`a8844b7`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a8844b7) [`7df3cfb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7df3cfb) [`3d64a05`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/3d64a05) [`b082f75`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b082f75) [`a9387b5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a9387b5) [`d5f3e7a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d5f3e7a) [`7caa8bb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7caa8bb)
- **ERNIE-Image previews at the right size** — Preview Size (area) made previews of about 8000 px that ran out of VRAM, and an explicit width and height came out at half size [`d5f3e7a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d5f3e7a)
- **DoRA NormFix** — a **NormFix** checkbox next to DoRA, on by default, in the 17 DoRA trainers. A DoRA trained on the 4-bit model could lose the likeness in ComfyUI even with good previews, because ComfyUI measures the layers on the full model; with NormFix the file is saved with the original model's sizes, and the likeness is the same as in the previews. The trainer downloads the small `dora_norms.safetensors` it needs (5–20 MB) before training if your model folder does not have it ([details](#️-lora-options-rslora-lora-dora-and-lokr)) [`3922b7e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/3922b7e)

**2026-11-15**

- **A finished job as a template** — in the **History** of the queue page, the ⧉ button opens that job's trainer with the settings it trained with, in a copy of their own: change what you want, give it another Project Name and train again. Your trainer settings are not touched ([how it works](#-job-queue)) [`0b9fd27`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/0b9fd27) ([#84](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/84))
- **DoRA in LTX 2.3 and Boogu** — the **DoRA** checkbox, now in 17 trainers. In LTX 2.3 it goes under rsLoRA / LoRA+; in Boogu under LoKr / Factor, and changing it starts a new training, like the rank or LoKr ([details](#️-lora-options-rslora-lora-dora-and-lokr)) [`7231939`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7231939)
- **DoRA in 4 more trainers: ERNIE-Image, Fibo 2.0, Ideogram 4 and SDXL** — the same **DoRA** checkbox, now in 15 trainers. In Fibo 2.0 and Ideogram 4 the file follows ComfyUI's fused layers (qkv, to_kv, w13) like their LoRAs do. SDXL also trains DoRA on the resnet convolutions with *All* targets, and its file matches the original weights exactly in ComfyUI ([details](#️-lora-options-rslora-lora-dora-and-lokr)) [`f443b04`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f443b04)
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **DoRA in 11 trainers** — a **DoRA** checkbox under LoRA Rank / Alpha in Z-Image, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Krea 2, Qwen-Image 2.1, Qwen-Image 2512, Ming-Image, MOSS-Image, Anima and Wan 2.2. Each layer also learns the size of every output row, apart from the usual LoRA: it often follows the dataset more closely at the same rank, with slower steps. It works with rsLoRA and LoRA+, and the file loads in ComfyUI like any LoRA, with `_dora` in its name. Trained and checked so far in Z-Image, MOSS-Image and FLUX.1 Dev ([details](#️-lora-options-rslora-lora-dora-and-lokr)) [`cf599ab`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/cf599ab)
- **Dataset Manager folds like the Training Chart** in every trainer: click its title to hide or show it (▶ / ▼), and the page remembers it. Closed, only the title with the image and caption counts stays [`64cba83`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/64cba83)

**2026-11-14**

- **Preview Every = 0 stays off** in every trainer: a saved 0 was replaced by the field's default when the trainer opened (50 in Fibo 2.0). The label now reads *Preview Every (0 = off)* and the **2b. Training Previews** header shows *every N steps* or *off*, also while collapsed [`b80d1f5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b80d1f5) ([#78](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/78))
- **Start Training checks the pre-cache** in every trainer: with no pre-cache, or with images or captions added, edited, removed or renamed after it, it says so and offers **Pre-cache, then train** (or **Train with the old cache**); the training waits in the queue until its pre-cache finishes well ([how it works](#-job-queue)). MiniMax-H3 and MiniMax-H3 Image now re-encode the samples whose caption or image changed instead of skipping them [`22fbe63`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/22fbe63) ([#79](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/79))
- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **MiniMax-H3 Image, edit LoRAs** — pairs `name_before` / `name_after` with the instruction in `name.txt`, packed as the official MiniMax-H3-Image edit pipeline does: the text encoder sees the before image as Picture 1 and the DiT gets it as a reference. Choose **LoRA Type → Edit** in the Pre-Cache panel. The edit pre-cache fits 16 GB by parking the language layers in RAM while the vision tower runs: ~0.7 s per pair instead of 30-46 s ([details](#minimax-h3-image--image-and-edit-loras---experimental)) [`565bfcc`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/565bfcc)
- **MiniMax-H3 Image: new defaults** from the first run with good likeness: LR 4e-4, rank 16 / alpha 32, constant with 50 warmup steps, 1500 steps. On a face dataset the previews averaged 45 % face match over the last 300 steps, with a best of 53.6 % [`4131db8`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4131db8) [`0e54da5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/0e54da5)
- **MiniMax-H3 Image: Preview LoRA Strength**, like the LoRA strength in ComfyUI, changeable while training [`a562106`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a562106)
- **MiniMax-H3 Image: VRAM guard** measured on the step's real peak, so it no longer reports a full card that is not full; after 20 steps the log says how many more resident blocks fit [`f2dfbf4`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f2dfbf4)
- New launcher image [`fffe716`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/fffe716)

**2026-11-13**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **MiniMax-H3 Image, image LoRAs (experimental)** — for the 6-step distilled MiniMax-H3-Image. The LoRA trains on MiniMax-H3-Image itself with a frozen de-distillation adapter that is not used when generating, downloaded by itself from `AcademiaSD/MiniMax-H3-Image-NF4-for-LoRA-Training`. On a face dataset it reached 40% face likeness at strength 1.0 and 44.5% at 1.3, against 28% when the LoRA is trained on the MiniMax-H3 video model and used on H3-Image. 1500 steps by default; Stop halts at once, and when the VRAM runs short training moves blocks back to RAM instead of slowing down. The LoRAs load in ComfyUI [`b608eeb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b608eeb) [`297fedc`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/297fedc) [`db7622b`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/db7622b)
- **MiniMax-H3: sharp previews** — image previews are decoded by the MiniMax-H3-Image VAE (only its 2.2 GB `vae/` folder, downloaded the first time), and the video VAE no longer leaves horizontal stripes, an orange cast or a broken grid on images and clips [`311008c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/311008c) [`f3ce0e0`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f3ce0e0)
- Captions in any encoding: `.txt` files saved by Notepad in the Windows code page no longer crash the pre-cache or show up empty (#71), from the Fibo 2.0 fix by [@Synergyart](https://github.com/Synergyart) [`350a410`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/350a410) [`9b9db6e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/9b9db6e)
- `Install_Triton&SageAtten220.bat` is now `Install_Triton_SageAtten220.bat`: the `&` broke it when started from a terminal (#74) [`40008f5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/40008f5)
- New cover images for every trainer card [`dbd1870`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/dbd1870)

**2026-11-12**

- Krea 2 LoKr: no more dtype error in the timestep embedding, and previews with the Turbo LoRA hook all 269 layers instead of 34 (also on Wan 2.2), by [@Synergyart](https://github.com/Synergyart) [`616d8d1`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/616d8d1) [`8d8a3bd`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/8d8a3bd)

**2026-11-04**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **FLUX.1 Dev, image LoRAs** — LoRA and LoKr on the transformer and T5-XXL in NF4, downloaded ready from `diffusers/FLUX.1-dev-bnb-4bit` with no token. 800 steps at 512² take about 16 minutes and peak at ~10 GB of VRAM on an RTX 5080 ([details](#flux1-dev--image-loras)) [`21965bb`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/21965bb)

**2026-11-03**

- **Wan 2.2 on 12 GB of VRAM**: the Pre-Cache has 448 x 448 and 480 x 480. At 448 x 448 (rank 8, both experts) training peaks at 10.4 GB, and 1-frame previews stay below that ([details](#wan-22-t2v-a14b--video-and-image-loras-high--low-noise)) [`e95a6ef`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e95a6ef)
- Launcher: the browser opens once the launcher is ready, without the error page first, and a trainer opens about 1.3 s sooner [`1dcb7f1`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/1dcb7f1)

**2026-11-02**

- **Dataset Forge: a character dataset from a few images, even one** — 🧬 in the Dataset Manager opens it: it captions the references, writes a character sheet, plans outfits, places and framings, and generates them with FLUX.3 Klein (or Fibo 2.0 / Qwen-Image 2.1 / FLUX.2 Klein 9B / Qwen-Image-Edit-2511), keeping only the images that pass the face likeness ([details](#-dataset-forge))
- **Face likeness in the previews**: a % on each preview and on the training chart, how much its face looks like the dataset's. Optional and off by default: the InsightFace models (non-commercial research only) are downloaded only after accepting their terms in a popup ([details](#-face-likeness-in-the-previews)) [`f0a45e2`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f0a45e2)
- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Wan 2.2 T2V-A14B, video and image LoRAs for the high noise and/or low noise expert** — images and clips in the same dataset, the experts in NF4 (downloaded ready from `AcademiaSD/Wan22-T2V-A14B-NF4-for-LoRA-Training`, or converted on your PC shard by shard), image and video previews with both experts and the lightx2v turbo LoRA (12 steps, ~2 min for a 1 s clip), and one LoRA per expert (`_high_noise` / `_low_noise`) for ComfyUI ([details](#wan-22-t2v-a14b--video-and-image-loras-high--low-noise)) [`d2be150`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d2be150) [`7b2f238`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7b2f238) [`591152c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/591152c)

**2026-10-31**

- <img src="https://img.shields.io/badge/MAJOR%20UPDATE-7c3aed?style=for-the-badge" alt="MAJOR UPDATE" height="22"> **Job queue: queue trainings and pre-caches of any trainer, even several of the same model, and they run one after another on the GPU** — a queue page to reorder, pause, resume or remove jobs and jump to the one training; Start asks *Add to queue?* while something trains; *New training for the queue* prepares the next one while the current one trains; *Pause all and exit* in the launcher, also on RunPod and other clouds; a failed job stays in the list saying why; **✎** edits a waiting job ([how it works](#-job-queue)) [`d7bc99e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d7bc99e) [`e0089ae`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e0089ae) [`94ecc4f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/94ecc4f) [`9bf31bf`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/9bf31bf) [`2468e99`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/2468e99)

**2026-10-25**

- **MOSS-Image edit LoRAs on armV5**: the latest [MOSS-Image-Edit-HQ](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ) is the default edit base now, with armV4 and chinoll's as options [`ab231b1`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/ab231b1)
- **MOSS-Image edit LoRAs on armV4**: [akhaliq's MOSS-Image-Edit-HQ](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ) is the new default edit base (it keeps the unedited parts of the image), with chinoll's as an option; the fused export is a normal LoRA ending in `_FUSED`, for ComfyUI's own edit nodes [`4709970`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4709970)

**2026-10-24**

- **MOSS-Image edit LoRAs**: before → after pairs trained on top of [chinoll's Moss-Image-Edit](https://huggingface.co/chinoll/Moss-Image-Edit), with edit previews, exported alone or fused with Moss-Image-Edit into one patch for ComfyUI [`a2f78ef`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a2f78ef)
- **Training chart in 3D**: a terrain of the loss, from the loss of each step to the smoothed trend, that you can rotate [`f8d4f9f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f8d4f9f)
- Saved LoRAs on the chart at their step: click one to download it or send it to your models folder to test it [`5bad871`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/5bad871)
- **Training chart**: a live loss chart under the console in every trainer, with markers for previews and checkpoints. Closed by default, it costs nothing until opened [`7b665b1`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7b665b1)
- AMD: VRAM read through ADLX on Windows and AMD GPUs listed in the GPU selector, by [@0xDELUXA](https://github.com/0xDELUXA) [`674447e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/674447e)

**2026-10-23**

- Upload the trained LoRAs to Hugging Face [`e2abfa8`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e2abfa8)

**2026-10-22**

- YuE2-3B marked as beta: AR is the default stage (it is the one that clones the voice) and the LoRA files carry their stage, `_AR` / `_NAR` [`77c9825`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/77c9825) [`a8c0699`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a8c0699)
- MOSS-Image frees the CUDA cache when training fills the VRAM [`f39a4cd`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f39a4cd)

**2026-10-21**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **YuE2-3B, song LoRAs, with an AR regularizer and fixed NAR conditioning** [`ba65373`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/ba65373) [`f76b32c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f76b32c)
- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Fibo 2.0 (BRIA), experimental, with the NF4 model downloaded from Hugging Face** [`951f22f`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/951f22f) [`a73d437`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a73d437)
- Launcher cards laid out evenly and responsively [`5c94e0a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/5c94e0a)
- Fixes: the Browse folder dialog [`28fc9b5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/28fc9b5), the Fibo 2.0 pre-cache on large images [`42a08e0`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/42a08e0), training options the interface does not send are kept [`152f270`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/152f270)

**2026-10-20**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Ming-Image Design, image and edit LoRAs for transparent designs; Save JSON lists the settings changed live** [`678554b`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/678554b) [`aa3a2f0`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/aa3a2f0)

**2026-10-19**

- Models, caches and outputs organized into `Models/`, `Cache_Data/` and `Outputs/`, with automatic migration [`078151d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/078151d) [`14f942e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/14f942e)
- LoRAs exported with normal file permissions [`4834fb4`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4834fb4)

**2026-10-18**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Qwen-Image 2512 / Edit 2511** [`a24d45d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a24d45d)
- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **Boogu Image Edit 0.1, with live settings and a preview size** [`5e8d055`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/5e8d055) [`7013c61`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7013c61)
- rsLoRA and LoRA+ in LTX-2.3 and MiniMax-H3 [`2e2a653`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/2e2a653)
- Edit previews with several ordered reference images [`69e3945`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/69e3945) [`f6d9efc`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f6d9efc)

**2026-10-17**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **MOSS-Image** [`7e485ac`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7e485ac)
- Tour video in the README [`afdf44c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/afdf44c)

**2026-10-16**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **FLUX.3 Image Klein, with its NF4 converter and captions in BFL's own formats** [`b860ae5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b860ae5) [`1f96b77`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/1f96b77) [`52deaa7`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/52deaa7)
- Before/after datasets train as edit LoRAs even with LoRA Type normal [`a5dbf92`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a5dbf92)
- The updater reinstalls URL-pinned packages when their URL changes [`ea6c0b5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/ea6c0b5)

**2026-10-15**

- Launcher: a running training is never cut when switching trainers, and going back works behind a proxy [`43da9a8`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/43da9a8) [`4ea74e2`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4ea74e2)

<details>
<summary><b>Earlier changes (2026-09-28 to 2026-10-14)</b></summary>

**2026-10-14**

- Trainers open in the launcher tab, with a back button, a glow on the one that is training and trainer switching [`4ed40ad`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4ed40ad)
- Windows 11 24H2: trainers are detected without `wmic` [`5432f33`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/5432f33)

**2026-10-12**

- LR scheduler selector in every trainer [`f8b2489`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f8b2489)
- GPU selector in the launcher [`07d2934`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/07d2934)

**2026-10-09**

- Mobile layout for the trainer interfaces and an Upload button for the edit preview image [`59817f3`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/59817f3)
- Failed uploads highlighted with a retry, and LoRA downloads named after the project [`8dd6154`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/8dd6154)
- Visual RefMods keep their source pictures [`8dc926a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/8dc926a)

**2026-10-08**

- **Experimental AMD (ROCm) support**: installers for Windows and Linux [`b8742cf`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b8742cf)
- Fix stale or mixed training previews [`4fc1fb6`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4fc1fb6)

**2026-10-06**

- <img src="https://img.shields.io/badge/NEW%20TRAINER-ff2d55?style=for-the-badge" alt="NEW TRAINER" height="22"> **ERNIE-Image** [`4067e13`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/4067e13)
- rsLoRA, LoRA+ and LoKr in the image trainers, with the option in the LoRA file name [`c46e4ee`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c46e4ee) [`7e3a800`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/7e3a800)
- Training keeps running when the browser is closed, per-file upload results and non-blocking notifications, by [@Synergyart](https://github.com/Synergyart) [`d350cca`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/d350cca)

**2026-10-05**

- **Translations**: the launcher, the trainers and their consoles in Spanish, German, French, Italian, Portuguese, Japanese and Korean [`c9676f3`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c9676f3) [`e3b1b51`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e3b1b51)
- Clear Dataset button in every trainer [`0acfcf5`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/0acfcf5)
- The updater updates the current branch and shows the new commits [`e7aef0d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e7aef0d) [`b82291d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b82291d)

**2026-10-04**

- <img src="https://img.shields.io/badge/NEW%20TRAINERS-ff2d55?style=for-the-badge" alt="NEW TRAINERS" height="22"> **SDXL (Pony, Illustrious, NoobAI, Juggernaut and RealVis presets) and Ideogram 4 (JSON captions)** [`12822e8`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/12822e8) [`6703a8c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/6703a8c)
- Password-protected remote access, configured from the launcher [`b786483`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/b786483) [`f12e412`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/f12e412)
- Dataset upload and LoRA download from the browser [`af53a9d`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/af53a9d)
- RunPod: Docker image and Deploy button [`de5bb82`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/de5bb82) [`64f7928`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/64f7928)
- `requirements.txt` and `LORALAB_PYTHON` to use your own Python environment [`a7c232a`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a7c232a)

**2026-10-03**

- <img src="https://img.shields.io/badge/NEW%20TRAINERS-ff2d55?style=for-the-badge" alt="NEW TRAINERS" height="22"> **Z-Image, Anima (BF16 or NF4) and FLUX.2 Klein 9B** [`385871e`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/385871e) [`0c30cd1`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/0c30cd1) [`6cb669c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/6cb669c)
- **Linux support**, by [@jonathanhecl](https://github.com/jonathanhecl) [`60ecb9c`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/60ecb9c)

**2026-10-01**

- README rewritten as a self-contained guide for the public release [`21b5ce7`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/21b5ce7)

**2026-09-30**

- Renamed to AcademiaSD LoRAlab Trainer Studio [`c8705f4`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/c8705f4)

**2026-09-29**

- LoRA export folder shared by all the trainers and settings in two columns [`89f68ad`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/89f68ad) [`db773a2`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/db773a2)

**2026-09-28**

- <img src="https://img.shields.io/badge/FIRST%20VERSION-6366f1?style=for-the-badge" alt="FIRST VERSION" height="22"> **Krea 2, LTX-2.3, MiniMax-H3 and Qwen-Image 2.1, one Python environment and a common launcher** [`72189d7`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/72189d7)

</details>

---

https://github.com/user-attachments/assets/8f3b6d3f-dbd5-45a4-8ae5-028e241c449a

<p align="center">
  <b>Train LoRAs for the latest image and video models on consumer NVIDIA GPUs (and AMD, experimental) — from 8 GB of VRAM.<br>
  One installation, one Python environment, one launcher. Every trainer in one place.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-blue.svg" alt="Windows">
  <img src="https://img.shields.io/badge/Linux-supported-yellow.svg" alt="Linux">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20RTX%2020xx%2B-green.svg" alt="NVIDIA">
  <img src="https://img.shields.io/badge/GPU-AMD%20RX%207000%20%7C%209000%20(experimental)-red.svg" alt="AMD (experimental)">
  <img src="https://img.shields.io/badge/Python-3.13-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.14%20cu130-orange.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/UI-Flask%20%2B%20HTML5-purple.svg" alt="Web UI">
  <img src="https://img.shields.io/badge/Languages-8-teal.svg" alt="8 languages">
  <a href="https://console.runpod.io/deploy?template=lfxvtg5rrb&ref=jbvdshm0"><img src="https://img.shields.io/badge/Deploy%20on-RunPod-673ab7.svg" alt="Deploy on RunPod"></a>
</p>

> 🧪 **Aviso:** se ha añadido soporte a muchos modelos de forma casi simultánea. Es posible que haya bugs, ajustes pendientes o que las configuraciones de entrenamiento y de previsualización por defecto no sean las adecuadas. Por favor, escribe en [Issues](../../issues) contando los problemas que encuentres o los ajustes con los que has conseguido mejores resultados. ¡Gracias!
>
> Las previsualizaciones no tienen por qué tener la calidad del LoRA final: sirven para seguir la evolución del entrenamiento y el parecido del personaje, objeto o estilo. La calidad final del LoRA compruébala en su interfaz (ComfyUI, Forge...), después de ajustar la fuerza del LoRA y con los ajustes de calidad del modelo que uses.
>
> 🧪 **Notice:** support for many models has been added almost at the same time. There may be bugs or rough edges, or the default training and preview settings may not be the right ones. Please open an [issue](../../issues) with the problems you find or the settings that gave you better results. Thank you!
>
> The previews do not have to reach the quality of the final LoRA: they are there to follow the training and the likeness of the character, object or style. Judge the final quality in the matching interface (ComfyUI, Forge...), after adjusting the LoRA strength and with the quality settings of the model you use.

**AcademiaSD LoRAlab Trainer Studio** brings together all the AcademiaSD LoRAlab trainers. Each model is loaded in **4-bit NF4**, the text encoder and the VAE run only once in a **pre-cache** stage, and 100 % of the GPU goes to training. Every trainer has the same web interface: dataset manager with an automatic captioner, live previews, exact-step resume and one-click export to ComfyUI. It also works from another device on your network: upload the dataset and download the LoRA from the browser.

New trainers are added **here**. One `Update_LoRAlab-TrainerStudio.bat` brings them to your existing installation, next to your models and projects — no new repository, no new environment.

| Trainer | Trains | Minimum VRAM |
| :--- | :--- | :--- |
| **Fibo 2.0** *(experimental)* | Image LoRAs (characters, objects, styles) **and edit LoRAs** (before → after) on BRIA Fibo 2.0 Dev | **8 GB** with block swap (5.3 GB peak with image LoRAs at 768², measured) |
| **Qwen-Image 2.1** | Image LoRAs (characters, objects, styles) **and edit LoRAs** (before → after) | 8 GB |
| **Qwen-Image 2512 / Edit 2511** | Image LoRAs on Qwen-Image-2512 **and edit LoRAs** on Qwen-Image-Edit-2511 (before → after); 20B in NF4 with block swap | **~4 GB** (512², measured) / 8 GB (edit at 1024²) |
| **Krea 2** | Image LoRAs (characters, objects, styles) for Krea 2 Raw and Turbo | **8 GB** with block swap (5.2 GB peak with previews at ~640×416, 4.2 GB at 1024², measured) |
| **Boogu Image Edit 0.1** | Edit LoRAs (before → after) and image LoRAs on Boogu-Image-0.1-Edit | **8 GB** with block swap (5.5 GB peak with edit LoRAs at 512², measured) |
| **Z-Image** | Image LoRAs (characters, objects, styles) for Z-Image and Z-Image-Turbo | 8 GB |
| **Ming-Image** *(experimental)* | Image LoRAs for transparent designs and edit LoRAs (before → after) on inclusionAI's Ming-Image 0.1 Design | **8 GB** with block swap (5.8 GB peak at 1024², measured) |
| **Anima** | Anime and illustration LoRAs (characters, styles) | **4 GB** (NF4) / 6 GB (BF16) |
| **Anima 2.9B** *(preview)* | Anime and illustration LoRAs (characters, styles) on Anima-2.9B, the 40-block Anima | **Under 6 GB** (NF4 at 512², measured) |
| **ERNIE-Image** | Image LoRAs (characters, objects, styles); supports rsLoRA, LoRA+ and LoKr | **Under 8 GB** (NF4; verified during training) |
| **FLUX.1 Dev** | Image LoRAs (characters, objects, styles) | **8 GB** with block swap (5.0 GB peak at 512², measured) |
| **FLUX.2 Klein 9B** | Image LoRAs (characters, objects, styles) **and edit LoRAs** (before → after) | **8 GB** with block swap (6.0 GB peak at 768², 5.8 GB with edit LoRAs at 1024², measured) |
| **FLUX.3 Image Klein** | Image LoRAs (characters, objects, styles) **and edit LoRAs** (before → after) | 8 GB |
| **MOSS-Image** | Image LoRAs (characters, objects, styles) on MOSS-Image Base or SFT **and edit LoRAs** (before → after, on top of armV5, armV4 or Moss-Image-Edit); supports rsLoRA, LoRA+ and LoKr | **6 GB** (512²) / 8 GB |
| **Ideogram 4** | Image LoRAs (characters, objects, styles), with JSON captions | **8 GB** with block swap (6.4 GB peak at 1024² with CFG previews, measured) |
| **Ideogram 4.6** | Image LoRAs (characters, objects, styles) **and edit LoRAs** (before → after), with JSON or plain captions | **8 GB** with block swap (4.8 GB peak at 512² with DoRA, measured) |
| **SDXL** | Image LoRAs for SDXL Base, Pony, Illustrious, NoobAI, Juggernaut, RealVis or your own SDXL checkpoint | **4 GB** (NF4) / 12 GB (BF16) |
| **LTX 2.5** | Image LoRAs, video LoRAs from clips, **video + audio** LoRAs and **edit IC-LoRAs** (before → after), on LTX-2.5; block swap | **8 GB** |
| **LTX-2.3** | Character and style LoRAs for LTX-2.3, trained from images (they usually load in LTX-2.5 too) | **8 GB** with block swap (5.2 GB peak at 768², measured) |
| **MiniMax-H3** | Video LoRAs from images, clips and audio, plus training-free **RefMods** | 8 GB |
| **MiniMax-H3 Image** *(experimental)* | Image LoRAs (characters, objects, styles) **and edit LoRAs** (before → after) on the 6-step distilled MiniMax-H3-Image, trained with a de-distillation adapter; 33B in NF4 with block swap | 8 GB (image LoRAs) / 10 GB (edit LoRAs), estimated from the VRAM plan with Resident Blocks on 0 |
| **Wan 2.2 (T2V-A14B)** | Video and image LoRAs from images and clips, for the **high noise** and/or **low noise** expert | **8 GB** with block swap (5.2 GB peak with images or 17-frame clips at 480p, both experts; 5.7 GB with a video preview, measured) |
| **YuE2-3B** *(experimental / beta)* | Song LoRAs: the AR clones the singer's voice, the NAR learns lyrics and phrasing | ~8 GB (NF4, measured on NAR) |

---

## 🇪🇸 Guía rápida en español

1. **Instalar:** en la carpeta donde quieras instalarlo, escribe `cmd` en la barra de direcciones del explorador y ejecuta
   `git clone https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio.git`
   (o descarga el ZIP desde el botón verde **Code → Download ZIP** y descomprímelo). Después, doble clic en **`Install_LoRAlab-TrainerStudio.bat`**: instala Git si no lo tienes, Python 3.13.1 y un único entorno `venv` para todos los entrenadores. Con GPU AMD usa **`Install_LoRAlab-TrainerStudio_AMD.bat`** (experimental; confirmado con una RX 7800 XT en Windows y MiniMax-H3).
2. **Abrir:** doble clic en **`Start_LoRAlab-TrainerStudio.bat`** y pulsa la tarjeta del entrenador que quieras. Mientras uno entrena, pulsar otra tarjeta la abre en otro puerto para preparar un trabajo de la cola.
3. **Entrenar:** nombre del proyecto → carpeta del dataset → *Crear Captions* (opcional) → *Iniciar Pre-Caché* → *Iniciar / Reanudar* → *Send to Models*. El modelo se descarga solo la primera vez.
4. **Actualizar:** doble clic en **`Update_LoRAlab-TrainerStudio.bat`**. Se conservan tus modelos, proyectos y ajustes, los nuevos entrenadores aparecen en el lanzador y se instalan las librerías nuevas que hagan falta.
5. **Desde otro equipo:** el botón **🌐 Remote access** del lanzador abre el entrenador a tu red con usuario y contraseña. Con **⬆ Subir** (o arrastrando archivos o un `.zip` al Dataset Manager) mandas el dataset desde ese equipo, y con **⬇ Descargar LoRA** te bajas el resultado.
6. **Previsualizaciones nítidas en ComfyUI:** algunos de estos modelos son lentos al generar, y conviene ver el resultado de forma anticipada, mientras se genera, para cancelar si no va bien. Para eso hace falta una buena previsualización. Mi recomendación: al usar tus LoRAs de Qwen-Image 2.1, Krea 2 o FLUX.2 / Klein 9B, pon el nodo **Model Preview Override** de [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) con el TAE de AcademiaSD correspondiente ([Qwen-Image 2.1](https://huggingface.co/AcademiaSD/TAE-Qwen-Image-2.1) · [Krea 2](https://huggingface.co/AcademiaSD/TAE-Krea-2) · [FLUX.2](https://huggingface.co/AcademiaSD/TAE_Flux2_AcademiaSD)) en `ComfyUI/models/vae_approx/`. Detalles en la sección *Sharp previews in ComfyUI*.
7. **Sin GPU potente:** entrena en la nube con **[RunPod](https://console.runpod.io/deploy?template=lfxvtg5rrb&ref=jbvdshm0)**. Es una plantilla ya preparada: eliges una GPU con CUDA 13, entras con el usuario `loralab` y la contraseña que aparece en *Logs → Container*, y al terminar paras y borras el pod. Detalles en la sección *RunPod*.
8. **Requisitos:** Windows 10/11, GPU NVIDIA **RTX 20xx / GTX 16xx o posterior** con driver **580 o superior** (o AMD **RX 7000 / RX 9000** de 16 GB, experimental), 8 GB de VRAM (4 GB para Anima y SDXL en NF4, 12 GB para SDXL en BF16) y 16 GB de RAM (32 GB recomendados).

**Cola de trabajos:** con un entrenamiento en marcha, *Iniciar / Reanudar* o *Iniciar Pre-Caché* en cualquier entrenador pregunta si añadirlo a la cola, con una copia de los ajustes de ese momento. Los trabajos se ejecutan uno tras otro en la GPU. El botón **Cola** del lanzador y de cada entrenador abre la página de la cola: lo que entrena ahora (progreso, tiempo restante y curva de loss) y lo que espera, que puedes reordenar arrastrando, pausar, continuar o quitar. Pausar guarda un checkpoint y deja el trabajo pausado en la cola; continuar sigue desde ese paso. Mientras un entrenador entrena, **➕ Nuevo entrenamiento en cola** abre un borrador del mismo entrenador en otro puerto para preparar el siguiente sin tocar el que entrena (ponle otro nombre de proyecto). Si un trabajo falla, se queda en la lista en rojo diciendo por qué (no se encuentra la pre-caché o el dataset, falta VRAM…); corrígelo y pulsa **↻** para reintentarlo. **✎** en un trabajo de la cola abre su entrenador con sus ajustes para cambiarlos: el botón de empezar pasa a ser **💾 Guardar cambios en la cola**. Mientras se hace la pre-caché, *Iniciar / Reanudar* sigue disponible y manda el entrenamiento a la cola. **⏻ Pausar todo y salir**, abajo en el lanzador, pausa el entrenamiento en curso guardando su checkpoint y cierra todo desde el navegador; al volver a abrir el lanzador la cola sigue sola donde estaba, empezando por ese entrenamiento. En RunPod y otras nubes el lanzador sigue abierto, con la cola pausada.

**Linux:** ya tiene soporte para Linux. Cada `.bat` tiene su `.sh` equivalente; la instalación y el uso están en [docs/Linux.md](docs/Linux.md). Gracias a **[Jonathan Hecl (@jonathanhecl)](https://github.com/jonathanhecl)** por aportarlo.

**LTX 2.5:** nuevo entrenador para **LTX-2.5** de Lightricks con cuatro tipos de LoRA: de imagen (personajes, estilos), de vídeo a partir de clips (movimientos, efectos), de **vídeo + audio** (**Train Audio**) y de **edición IC-LoRA** (pares `nombre_before` / `nombre_after`, de imágenes o clips). Funciona **desde 8 GB de VRAM** con block swap; **VRAM Profile** simula tarjetas menores. Con clips, pulsa primero **Prepare clips** (24 fps y 8n+1 fotogramas sin recortar el final). Las previews de clips salen en `.mp4` con el sonido generado. Descarga `AcademiaSD/LTX25-NF4-for-LoRA-Training` (26,3 GB) la primera vez. Detalles en la sección *LTX 2.5* y en [docs/README_LTX25.md](docs/README_LTX25.md).

**FLUX.1 Dev:** nuevo entrenador de LoRAs de imagen para **FLUX.1 [dev]** de Black Forest Labs (FLUX.1 [dev] Non-Commercial License). Se descarga ya en **NF4** (13,5 GB, sin token) y los dos text encoders solo se usan en el pre-caché. Detalles en la sección *FLUX.1 Dev*.

**MiniMax-H3 Image:** nuevo entrenador (experimental) de LoRAs de imagen y de edición (antes → después) para **MiniMax-H3-Image**, el modelo de imagen destilado a 6 pasos. El LoRA se entrena sobre el propio H3-Image con un adaptador de des-destilación congelado, que no se usa al generar. Para editar, elige **LoRA Type → Edit** en el panel de Pre-Cache y usa pares `nombre_before` / `nombre_after` con la instrucción en `nombre.txt`, por ejemplo `Edit <Picture 1>. Make it TOSTIOK style.`. El pre-caché de edición cabe en 16 GB porque aparca las capas de lenguaje en la RAM mientras corre la torre de visión. Detalles en la sección *MiniMax-H3 Image*.

**FLUX.3 Image Klein:** nuevo entrenador de LoRAs normales y de edición (antes → después) para FLUX.3 Image Klein Base, desde 8 GB de VRAM. El captioner escribe en los formatos propios de FLUX.3 (prosa detallada, y opcionalmente con tabla de cajas `<id>`; en edición, la instrucción con `<ref_image_0>`). Necesita la versión nueva de diffusers: ejecuta **`Update_LoRAlab-TrainerStudio.bat`** antes de abrirlo. Detalles en la sección *FLUX.3 Image Klein*.

**Fibo 2.0:** nuevo entrenador de LoRAs de imagen y de edición (antes → después) para **Fibo 2.0 Dev** de BRIA (8,1 B, CC BY-NC 4.0, uso no comercial). El transformador va en **NF4** (5,2 GB de VRAM) y el text encoder (Qwen3-VL-4B) solo se usa en el pre-caché. Necesita la versión nueva de diffusers (con `BriaFibo2Pipeline`): ejecuta **`Update_LoRAlab-TrainerStudio.bat`** antes de abrirlo. Detalles en la sección *Fibo 2.0*.

**Ming-Image:** nuevo entrenador de LoRAs de imagen y de edición (antes → después) para **Ming-Image 0.1 Design** de inclusionAI, el modelo que genera el canal alfa: los diseños transparentes. El captioner escribe los captions en el JSON estilo Figma del propio modelo. El "text encoder" es un MLLM completo (BailingMoE-V2 + ViT) en NF4. La tarea oficial de edición trabaja a 1024. Detalles en la sección *Ming-Image*.

**MOSS-Image:** nuevo entrenador de LoRAs de imagen para MOSS-Image de OpenMOSS (Apache 2.0), sobre **Base** (el recomendado para LoRAs) o **SFT**, con la misma pre-caché para los dos. Entrena a 512² con menos de 6 GB de VRAM. El text encoder (Qwen3.5-9B) se elige en el pre-caché: BF16 exacto repartido entre GPU y RAM (por defecto), INT8 o NF4. Las previews pueden usar el adaptador turbo de 4 pasos de darask0 (unos 4 s por imagen en vez de 43 s). Detalles en la sección *MOSS-Image*.

**Wan 2.2:** nuevo entrenador de LoRAs de vídeo e imagen para **Wan 2.2 T2V-A14B** (Apache 2.0), con imágenes y clips en el mismo dataset. Wan 2.2 tiene dos expertos de 14B: el de **ruido alto** (composición y movimiento) y el de **ruido bajo** (detalle, caras, estilo). *Experto a entrenar* elige cuál aprende: ruido bajo (basta para personajes y estilos), ruido alto (movimientos nuevos) o los dos (por defecto), con un LoRA para cada uno (`_high_noise` / `_low_noise`); en ComfyUI cada uno va en su modelo. Los expertos se descargan ya en NF4 (~7,6 GB cada uno) de `AcademiaSD/Wan22-T2V-A14B-NF4-for-LoRA-Training`; si ese repo aún no tiene uno, se descarga del original shard a shard (57 GB en FP32), se convierte a NF4 en tu PC y se borra cada shard. Las previews pueden usar el LoRA turbo lightx2v (12 pasos, unos 2 minutos por clip de 1 s). Desde 8 GB de VRAM con block swap: imágenes y clips de 17 fotogramas a 480p, con los dos expertos. Los clips necesitan **ffmpeg** en el PATH. Detalles en la sección *Wan 2.2*.

**Parecido facial:** encima de las previews, **👤 Parecido facial → Activar...** pone en cada preview (y sobre su círculo en la gráfica del entrenamiento) el % de parecido de su cara con la del dataset. En las previews de un LoRA, un 45% o más es mucho parecido (verde) y un 30-45%, parecido parcial (naranja); las fotos reales de la misma persona suelen dar más. También en las previews de vídeo, con su primer fotograma. No se descarga por defecto: los modelos de InsightFace son solo para investigación no comercial, y antes de descargarlos hay que aceptar en una ventana que se usan bajo tu responsabilidad y sin fines comerciales. Funciona en la CPU, también en RunPod. Detalles en la sección *Face likeness in the previews*.

**Prompts propios en las previews:** en **2b. Training Previews**, **Custom Prompts (0-4)** pone hasta 4 prompts tuyos: cada ronda de previews hace una imagen por prompt, o una sola con uno al azar (**One random prompt per preview**). Con 0 se usan las captions del dataset (Caption Mode). Los codifica el Pre-Cache; si los cambias durante el entrenamiento y pulsas **Save JSON**, se codifican en la CPU y el trainer pasa a usarlos (en LTX y MiniMax-H3 solo los codifica el Pre-Cache). En los entrenadores de edición con varias imágenes de referencia, **One image per prompt** hace que cada prompt edite su propia imagen. Al abrir una preview se ve el prompt con el que se hizo. Detalles en la sección *Custom prompts in the previews*.

**Asistente de ajustes:** **🪄 Suggest settings**, arriba en *2. Training Settings* de los trainers de imagen, propone los ajustes según lo que entrenes (personaje, estilo u objeto) y el número de imágenes, partiendo de los valores por defecto de ese modelo: pasos, learning rate, rank y alpha, scheduler, warmup, cada cuánto guardar y hacer previews, la máscara del sujeto, la protección de salida y el tipo de caption. Enseña el valor actual y el propuesto, y aplica los que marques. Detalles en la sección *Settings assistant*.

**Analizador del dataset:** **🔍 Analyze**, en la barra del Dataset Manager, revisa el dataset antes de entrenar: imágenes duplicadas, borrosas o pequeñas, caras que faltan o que se parecen poco al resto, captions que faltan, sin trigger o casi iguales, y frases que se repiten en casi todos (si son rasgos fijos de la persona, recomienda los captions *Character*). Lo sugerido viene marcado y **Apply changes** lo aplica tras confirmar: las imágenes que quitas pasan a la subcarpeta `_removed` (no se borran), añade el trigger y quita los rasgos repetidos de los captions. **📋** vuelve a abrir el último informe. Detalles en la sección *Dataset analyzer*.

**Dataset Forge:** con pocas fotos de una persona (desde 1), **🧬 Dataset Forge** en la barra del Dataset Manager crea un dataset de personaje. *Analizar* escribe los captions que falten y una ficha con los rasgos fijos (edad, pelo, ojos). El *plan* combina encuadre, ropa, lugar (mitad interiores, mitad exteriores), luz, ángulo y expresión, y se puede editar línea a línea. *Generar* usa FLUX.3 Klein (FLUX Kommunity License), con las imágenes más naturales: anatomía limpia, poses nuevas y el encuadre pedido. En calidad *Rápida* (por defecto) usa la LoRA turbo PDD de NoiseToNova: 4 u 8 pasos, unos 12 o 25 s por imagen, con más parecido pero un aspecto más maquillado; *Mejor calidad* va de 12 a 50 pasos (16, unos 85 s por imagen), más natural. También se puede elegir Fibo 2.0 (CC BY-NC, el de más parecido, unos 5 min por imagen), Qwen-Image 2.1 (licencia Qwen Research, no comercial; rápido, pero con cuerpos a veces desproporcionados), FLUX.2 Klein 9B o Qwen-Image-Edit-2511 (Apache 2.0). El plan reparte la mitad de las imágenes en primeros planos. Solo guarda las imágenes que pasan el parecido facial mínimo (60% por defecto); las demás van a `_rejected`. El resultado va a una carpeta nueva (la de origen no se toca), con un caption por imagen sin los rasgos fijos, para que el trigger aprenda la identidad. **📂 Usar en el Dataset Manager** la carga en el entrenador. Antes de generar hay que confirmar que tienes derecho o permiso para usar las imágenes de esa persona. Detalles en la sección *Dataset Forge*.

**Curva de LR nueva al reanudar:** la curva del LR cubre siempre todo el entrenamiento, del paso 0 a Total Steps. Si entrenas 1000 pasos con `cosine` de 4e-4 a 4e-5, subes Total Steps a 2000 y reanudas, el paso 1001 está a mitad de la curva de 2000 pasos y el LR vuelve a subir a ~2,3e-4. Con **New LR curve on resume** (debajo del LR Scheduler) la curva empieza de nuevo al reanudar: desde el LR que pongas hasta su mínimo en el último paso, sin warmup; por ejemplo, con LR 1e-4 los 1000 pasos siguientes van de 1e-4 a 1e-5. Detalles en la sección *LR scheduler*.

**Protección de salida:** debajo del LR Scheduler, **Output preservation** conserva lo que el modelo ya sabe mientras el LoRA aprende el trigger. En cada paso usa también el caption con el trigger cambiado por una palabra de clase (`woman`, `man`, `dog`…) y penaliza que el LoRA cambie la salida del modelo para ella: el trigger aprende a la persona, pero *woman* sigue siendo la mujer del modelo base, así que el LoRA no contamina a otras personas y combina mejor con otros LoRAs (la idea de la DOP de ai-toolkit). **Strength** 0,5 por defecto y **Every N steps** 1; cuesta unas 2,2 veces más tiempo. Usa un learning rate fijo (con Prodigy el LR baja mucho) y captions de tipo *Character*. **Preservation heatmap** guarda cada 100 pasos un mapa de dónde sigue cambiando el LoRA al modelo base, en su panel y en la gráfica. Detalles en la sección *Output preservation*.

**Pérdida con máscara:** debajo del LR Scheduler, **Masked loss (subject)** hace que el LoRA aprenda el sujeto y no los fondos del dataset. Antes de entrenar, BiRefNet (MIT, unos 0,2 GB, se descarga la primera vez) recorta el sujeto de cada imagen, y la pérdida pesa 1 en el sujeto y **Background weight** (0,1 por defecto) en el fondo. Las máscaras se guardan en la carpeta de la pre-caché y una hoja con todas aparece encima de las previews. No ralentiza el entrenamiento y se combina con la protección de salida. Detalles en la sección *Masked loss*.

**Captions de personaje:** junto al prompt del captioner, **General** es la descripción larga de siempre (para estilos y objetos) y **Character** escribe captions cortos sin los rasgos fijos de la persona (cara, pelo, ojos, piel, edad), solo lo que cambia entre fotos, para que el trigger aprenda la identidad.

**Optimizador:** encima del LR Scheduler, **Optimizer** elige el algoritmo que entrena el LoRA: `AdamW` (por defecto, como siempre), `AdamW 8-bit` (menos VRAM; es el de siempre en Krea 2), `Prodigy` (calcula solo el learning rate, así que el campo Learning Rate se oculta) o `Adafactor` (menos VRAM que AdamW). Prodigy tarda unos 200-300 pasos en encontrar el LR: úsalo con 1000 pasos o más; con `cosine` lo baja después hasta el final. Con Prodigy no se usa LoRA+. Detalles en la sección *Optimizer*.

**LR Scheduler:** debajo del learning rate puedes elegir cómo cambia durante el entrenamiento: `cosine` (por defecto: sube durante el warmup y baja suavemente hasta el 10%), `constant` (el mismo LR de principio a fin, como el entrenador de Civitai), `constant_with_warmup`, `linear` o `cosine_with_restarts` (repite la curva tantas veces como indique *Ciclos*). Si no lo tocas, cada entrenador funciona igual que antes. Detalles en la sección *LR scheduler*.

**Idiomas:** la interfaz y los mensajes de consola están en inglés, español, alemán, francés, portugués, italiano, japonés y coreano. Elige el idioma en el selector **🌍 Language** de la parte inferior del lanzador y pulsa **💾 Save settings**; por defecto está en inglés. Los prompts de los captions siguen siempre en inglés, que es lo que entienden los modelos. Detalles en la sección *Languages*.

> ⚠️ **Sobre los valores por defecto:** las pruebas se han hecho para comprobar que cada entrenamiento funciona, no para buscar el mejor rendimiento ni la mejor calidad. Haz tus propias pruebas con distintas configuraciones (pasos, learning rate, rank, resolución, captions) para mejorar la calidad de tus LoRAs.

---

## 📉 Smaller downloads

Each trainer downloads **only what it uses**, already quantized. The table compares the official full-precision model, what the previous standalone LoRAlab downloaded, and what Trainer Studio downloads now (sizes from the Hugging Face repositories, in GB):

| Trainer | Official model | LoRAlab before | **Trainer Studio now** | What changed |
| :--- | ---: | ---: | ---: | :--- |
| **Krea 2** | 62.0 | 43.2 | **17.0** | The BF16 transformer (26.3 GB) is no longer downloaded or used: the model is built directly from its NF4 weights. |
| **LTX 2.5** | ~70 | — | **26.3** | New trainer: the full transformer (9.6 GB NF4 + 0.85 GB BF16), the Gemma 4 12B text encoder in NF4 (7.2 GB), connectors, VAEs and vocoder, from `AcademiaSD/LTX25-NF4-for-LoRA-Training`. The official Diffusers repo is gated; this one is not. |
| **LTX-2.3** | 101.3 | 111.1 | **32.2** | The BF16 transformer (38.0 GB) and the FP32 Gemma 3 text encoder (48.8 GB) are replaced by NF4 versions (9.8 GB + 7.8 GB). |
| **Qwen-Image 2.1** | ~32 (BF16) | 21.9 | **21.9 / 14.4 / 11.0** | Only the text encoder you pick is downloaded: BF16 (exact, default) / INT8 / NF4. |
| **MiniMax-H3** | 498.5 | 41.4 | **41.4** | The 33B model ships in NF4 from the start. |
| **MiniMax-H3 Image** | 204.0 | — | **38.4** | New trainer: the 33B transformer in NF4 (17.2 GB), its VAE (2.3 GB) and the de-distillation adapter (0.5 GB) from `AcademiaSD/MiniMax-H3-Image-NF4-for-LoRA-Training`, plus the Qwen3-VL text encoder in NF4 (18.4 GB) from the MiniMax-H3 NF4 repo. If MiniMax-H3 is already installed, the text encoder is not downloaded again (~20 GB). |
| **Z-Image** | 20.5 | — | **5.9** | New trainer: the 6B transformer (12.3 GB) and the Qwen3-4B text encoder (8.0 GB) in NF4 (3.4 GB + 2.7 GB). |
| **Anima** | 5.6 | — | **5.6** | New trainer: the official diffusers version of Anima-Base. The 2B model trains in BF16, or in NF4 quantized when loading (nothing extra to download). |
| **Anima 2.9B** | 5.8 (transformer only) | — | **7.3** | New trainer: the diffusers version of Anima-2.9B (`v2ray/Anima-2.9B-preview-v1-diffusers`), with its 40-block transformer (5.6 GB), its own LLM adapter, and the Qwen3-0.6B text encoder and VAE of Anima. It trains in BF16, or in NF4 quantized when loading. |
| **SDXL** | ~7 per model | — | **~7 per model** | New trainer: only the preset you pick is downloaded (one `.safetensors` file); your own checkpoint downloads nothing. |
| **Ideogram 4** | 16.1 (NF4) | — | **16.1** | New trainer: the official NF4 release, which includes the unconditional transformer used only by the previews. It is downloaded from Unsloth's ungated mirror (same weights, no license gate or token needed); the Ideogram license still applies. |
| **Ideogram 4.6** | 10.6 (NF4) | — | **10.6** | New trainer: the official NF4 release (transformer 5.3 GB, Qwen3-VL text encoder 5.2 GB, VAE), downloaded from `AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training`, an unchanged copy of `ideogram-ai/Ideogram-4.6-dev-nf4` without the license gate (no token needed); the Ideogram license still applies. Its example images and magic-prompt LoRA (~3 GB) are not included. |
| **FLUX.1 Dev** | 33.7 | — | **13.5** | New trainer: the 12B transformer (23.8 GB) and the T5-XXL text encoder (9.5 GB) in NF4 (6.7 GB + 6.3 GB), from `diffusers/FLUX.1-dev-bnb-4bit`. |
| **FLUX.2 Klein 9B** | 34.7 | — | **8.8** | New trainer: the 9B transformer (18.2 GB) and the Qwen3-8B text encoder (16.4 GB) in NF4 (4.9 GB + 3.8 GB; only the 28 text encoder layers Klein reads). |
| **Qwen-Image 2512 / Edit 2511** | 57.8 each | — | **26.8 / 18.6 / 15.7** | New trainer: the 20B transformer of 2512 or Edit-2511 in NF4 (9.9 GB each; only the one you train on is downloaded) and the Qwen2.5-VL-7B text encoder you pick: BF16 (exact, default) / INT8 / NF4. The optional Lightning turbo LoRA adds 0.85 GB. |
| **MOSS-Image** | 27.2 | — | **20.2 / 13.2 / 9.9** | New trainer: the 5B transformer of Base or SFT in NF4 (3.1 GB each; only the one you train on is downloaded) and the Qwen3.5-9B text encoder you pick: BF16 (exact, default) / INT8 / NF4. The optional turbo preview adapter adds 1.2 GB. |
| **Wan 2.2 T2V-A14B** | 126.2 | — | **~19.5 / ~27** | New trainer: one expert / both, downloaded already in NF4 (~7.6 GB each) from `AcademiaSD/Wan22-T2V-A14B-NF4-for-LoRA-Training`. An expert that repo does not have yet is downloaded from the original shard by shard (57.2 GB in FP32: 69.0 / 126.2 GB in total) and converted to NF4 on your PC, deleting each shard as it goes. On disk it takes **~19.5 GB** with one expert and **~27 GB** with both (UMT5-XXL text encoder and VAE: 11.9 GB). |
| **ERNIE-Image** | 31.6 | — | **~6.7** | New trainer: downloads the prepared NF4 transformer and Ministral 3B text encoder from `AcademiaSD/Ernie-NF4-for-LoRA-Training`. The optional prompt enhancer is not needed for training. |

The automatic captioner adds, only the first time you use it: **nothing** for Krea 2 (it uses Krea 2's own text encoder), **5.5 GB** for Qwen-Image 2.1 when its text encoder is not already the NF4 one and for LTX-2.3, Z-Image, Anima, FLUX.2 Klein 9B and Ideogram 4 (Qwen3-VL-8B NF4, shared by all of them), and **8.9 GB** for MiniMax-H3 (Qwen3-VL-4B).

> **Upgrading from an old standalone LoRAlab?** Copy its model folder into `Models/` instead of downloading it again. Legacy model, cache and output folders in the project root are moved automatically on first start. Then you can delete what is no longer used: `Models/Krea-2-NF4/transformer` (~26 GB) and, in `Models/LTX23-NF4`, the `transformer` (~38 GB) and `text_encoder` (~49 GB) folders.

---

## 🖥️ Requirements

| | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11, or 64-bit Linux ([docs/Linux.md](docs/Linux.md)) | Windows 11 |
| **GPU** | NVIDIA **RTX 20xx / GTX 16xx or newer** (compute capability 7.5+) with **8 GB VRAM** (4 GB for Anima and SDXL in NF4, 10 GB for MiniMax-H3 Image edit LoRAs, 12 GB for SDXL in BF16) | 12–24 GB VRAM |
| **AMD GPU** *(experimental)* | Radeon **RX 7000 / RX 9000** or Ryzen AI Max (Strix Halo) with 16 GB of VRAM, using the AMD installer (see *Installation*). Confirmed on an RX 7800 XT 16 GB under Windows with MiniMax-H3 | — |
| **Driver** | NVIDIA **580 or newer** (CUDA 13). AMD: a recent Adrenalin driver on Windows, or `amdgpu` on Linux | Latest |
| **RAM** | 16 GB | 32 GB |
| **Disk** | The model of each trainer you use (table above) plus your datasets and caches | SSD |
| **Other** | Internet the first time each model is used. MiniMax-H3, Wan 2.2 and LTX 2.5 clips and audio files need **`ffmpeg`** in the `PATH`. | |

Python, Git and every library are installed by the installer. GTX 10xx and older cards are **not** supported: PyTorch for CUDA 13 starts at the RTX 20xx generation.

---

## 📦 Installation

**Option A — Git (recommended, makes updating easy).** Open the folder where you want to install it, type `cmd` in the address bar of the Windows Explorer, press Enter and run:

```bash
git clone https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio.git
```

**Option B — ZIP.** Press the green **Code** button → **Download ZIP** and unzip it where you want to install it (the folder is called `AcademiaSD_LoRAlab-TrainerStudio-main`).

Then, inside the folder:

1. Double-click **`Install_LoRAlab-TrainerStudio.bat`**. It installs Git if it is missing (Windows asks for permission), Python 3.13.1 if it is missing, and one `venv` shared by every trainer: PyTorch 2.14 (CUDA 13.0), Diffusers from GitHub, Transformers, PEFT, bitsandbytes, Flask and the rest. It takes a while; at the end it shows the detected GPU and versions.
2. *(Optional)* Double-click **`Install_Triton_SageAtten220.bat`** for Triton and SageAttention 2.2.

Pick a disk with plenty of free space: every model is downloaded into this folder.

**AMD GPUs (experimental).** Use **`Install_LoRAlab-TrainerStudio_AMD.bat`** (Windows) or **`Install_LoRAlab-TrainerStudio_AMD.sh`** (Linux) instead of the normal installer. It asks for your GPU family (RX 7000, RX 9000 or Ryzen AI Max / Strix Halo) and installs PyTorch ROCm from AMD's TheRock nightly builds. It is based on [a user's guide](https://civitai.com/articles/36293/training-krea-2minimax-h3etc-lora-on-low-vram-low-ram-amd-gpu-windows), and the same user [confirmed the installer](../../issues/8) on an **RX 7800 XT 16 GB under Windows**: a full MiniMax-H3 training at about 7 s/step, with no errors. The other trainers are not confirmed yet on AMD; results are welcome in that issue. Attention runs on PyTorch's native kernels (SageAttention is NVIDIA only). Do not run `Install_Triton&SageAtten220`, it is NVIDIA only. On Linux you need the `amdgpu` driver and your user in the `render` and `video` groups.

The **VRAM panel** of the trainers reads the real usage of the whole AMD GPU: on Windows through AMD's [ADLX](https://gpuopen.com/adlx/), which comes with the Adrenalin driver (the AMD installer and the updater install its Python package, `amd-adlx`; older installs with `tools/all-smi/` keep working); on Linux straight from the `amdgpu` driver, with nothing to install. The trainers that fit part of a model in the free VRAM also ask ADLX on Windows, because PyTorch for ROCm there only counts its own process, not the desktop or other programs. With two or more AMD GPUs, the launcher's GPU selector lists them too.

**Linux.** Every `.bat` has a `.sh` equivalent with the same name (`Install_LoRAlab-TrainerStudio.sh`, `Start_LoRAlab-TrainerStudio.sh`, `code/Run_LoRAlab-<Model>.sh`…) and the launcher picks the right one. Install and usage steps are in [docs/Linux.md](docs/Linux.md).

## 🔄 Updating

Double-click **`Update_LoRAlab-TrainerStudio.bat`**. It brings the latest version from GitHub — including any new trainer — and keeps your models, datasets, projects, LoRAs and settings, which are never part of the repository. Then it installs any new or updated library from `requirements.txt`, the single list the installers and the updater share. If the installation was made from the ZIP, the updater turns it into a Git installation the first time. What each update brought is in the [Changelog](#-changelog).

---

## 🚀 Using it

**`Start_LoRAlab-TrainerStudio.bat`** opens the launcher in your browser (`http://127.0.0.1:4990`). Click a trainer: its console window and its web interface (`http://127.0.0.1:5000`) open on their own. The trainer opened from a card uses port 5000. While one is training, clicking another card opens it on the next free port (5001, 5002…) so you can prepare a job for the [job queue](#-job-queue) without stopping the one that trains. Each trainer can also be started directly with its `code\Run_LoRAlab-<Model>.bat`.

Every trainer follows the same five steps:

1. **Project and dataset.** Type a project name, an optional trigger word, and pick the dataset folder with **Browse**. Each image needs a `.txt` caption with the same name. From another device, **⬆ Upload** in the Dataset Manager (or dragging files or a `.zip` onto it) copies them into that folder.
2. **Captions** *(optional)*. **Create Captions** writes a caption for every image with a vision-language model, trigger word first. The prompt is editable and **Overwrite** off only fills the missing ones. Review them in the **Dataset Manager**: click an image to edit its caption, use **Append / Replace / Remove** to change a common text in every caption, delete images, clear all captions, or empty the whole dataset folder with **Clear Dataset** (it asks you to type the number of files; subfolders are kept).
3. **Pre-Cache.** Choose the resolution and press **Start Pre-Cache**. The text encoder and the VAE run once and their output is stored on disk; the first time, the model is downloaded. Running it again skips the images that did not change.
4. **Train.** Set steps, learning rate, rank and alpha, and press **Start / Resume**. Watch the progress, VRAM, RAM and GPU temperature, and the previews (each trainer has its own previews panel). **Stop Training** saves the exact step: press **Start / Resume** again — even days later — to continue without losing a step. To train longer, raise the steps and press it again.
5. **Export.** Type the final name, pick your ComfyUI / Forge / A1111 `models/loras` folder and press **Save Path** — the folder is remembered for **every** trainer — then **🚀 Send to Models**. **⬇ Download LoRA** lists the final LoRA and the step checkpoints and saves the one you pick on the device you are browsing from.

Also in every trainer:

- **Live settings:** while training, change steps, save/preview frequency, preview settings or learning rate and press **Save JSON**; the change applies on the next step.
- **Delete Pre-Cache / Delete Training** empty the current project's folders (the dataset is never touched).
- Exported LoRAs carry kohya-style metadata (trigger word, rank, steps, resolution) that CivitAI and LoRA managers read.
- **Several NVIDIA GPUs?** Pick the one to train with in **🎮 GPU**, next to the language at the bottom of the launcher, and press **💾 Save settings**. It applies to the trainers opened from then on, and the VRAM panel shows that card. *Automatic* keeps CUDA's choice, which puts the card it considers fastest first, not always the one with more VRAM. The selector only appears with two or more NVIDIA cards.
- Optional **Hugging Face token** for faster downloads. Your settings and token are stored in `settings\`, which is never uploaded.
- Models live under `Models/`. Each project uses `Cache_Data/cached_data_<model>_<project>` for the pre-cache and `Outputs/<model>_lora_output_<project>` for checkpoints, previews and LoRAs. Legacy root folders are moved automatically on first start. Migration is skipped while a training or captioning process is running.

---

## 🧾 Job queue

Queue trainings and pre-caches, from one trainer or several, and they run one after another on the GPU.

- **Adding jobs.** While something is training, **Start / Resume** or **Start Pre-Cache** in any trainer asks *Add to queue?* instead of starting. The job keeps a copy of the settings saved at that moment, so you can go on changing that trainer for the next one. With the GPU free, a training starts at once as before, and it shows in the queue too.
- **Missing or outdated pre-cache.** **Start / Resume** checks the project's pre-cache against its dataset. With no pre-cache, or with images or captions added, edited, removed or renamed after it, it lists what changed and offers **Pre-cache, then train**: the pre-cache starts and the training waits in the queue until it finishes well (if it fails, the training keeps waiting until you retry it). **Train with the old cache** trains anyway. Without the launcher the page itself waits for the pre-cache, so keep it open.
- **Training after its pre-cache.** While a trainer runs its pre-cache, its **Start / Resume** stays available: the training goes to the queue and starts as soon as the pre-cache finishes.
- **Editing a waiting job.** **✎** on a job of the queue opens its trainer with that job's settings, and its start button becomes **💾 Save changes to the queue**. The job does not start while you edit it; **Cancel** leaves it as it was.
- **Another trainer while one trains.** Click its card in the launcher: it opens on another port without closing the one that trains.
- **Another training of the same model.** While a trainer trains, **➕ New training for the queue** appears under Start / Stop. It opens a draft of that trainer on another port, starting from the current settings but saving to its own copy: change the project, dataset or anything else without touching the training in progress, and its Start adds it to the queue. Give the draft its own project name, so it does not overwrite the project folder of the one training.
- **The queue page.** The **Queue** button, in the launcher and in every trainer, opens it in the same tab: the job training now, with its progress, time left and loss curve; the jobs waiting, which you drag to change their order, pause, resume or remove; and the history. **Go to the training** opens that job's trainer, with its console, chart and previews, also in the same tab. In the history, **⧉** uses a finished job as a template: it opens its trainer with the settings of that job, in a copy of their own, to change what you want and train again. Give it another Project Name: with the same name, Start / Resume continues the finished training instead of starting a new one.
- **Pause and resume.** Pausing a job, the one training or one waiting, keeps it in the queue as paused: the one training saves a checkpoint and stops, and the next one starts. Resuming it continues from that step. This also works for a training started directly from its trainer. **Pause the queue** lets the current job finish and starts nothing new; **Stop if a job fails** pauses the queue when a job fails.
- **When a job fails** it stays in the list, in red, saying why in plain words (the pre-cache or the dataset was not found, not enough VRAM…) with the console line below. The next job starts meanwhile. Fix the cause and press **↻** to queue it again (at the end, so a Pre-Cache added for it runs first), or add the job again and it replaces the failed one. A job that hangs and does not answer **Remove** or **Pause** is closed after 30 s (3 min when pausing); pressing **Remove** again closes it at once.
- **Each job runs in its own trainer,** opened without a window on a free port (5001, 5002…). What you save in that trainer applies only to that job, never to your trainer settings. If the launcher is closed while a job trains, the job shows as paused (interrupted) and can be resumed.
- **⏻ Pause all and exit,** at the bottom of the launcher, pauses the job training (with its checkpoint), closes every trainer and job and then the launcher itself, all from the browser. Next time you open the launcher, the queue continues on its own where it was, starting with that training from its checkpoint. On RunPod and other clouds, or when used remotely, the launcher stays open so the page keeps working, with the queue paused: turn off **Pause the queue** to carry on.
- Behind a reverse proxy or on RunPod only ports 4990 and 5000 are published: the queue works, but **Go to the training** needs the job's port to be reachable.

---

## 🎯 Custom prompts in the previews

In **2b. Training Previews** of every trainer, **Custom Prompts (0-4)** sets how many prompts of your own the previews use.

- **0** — the previews use the dataset captions, as chosen in **Caption Mode** (First, Random, Rotate 4).
- **1 to 4** — a box appears for each prompt, and each preview round makes one image per prompt: `preview_step_N.png`, `preview_step_N_2.png`… In the gallery they show as *Step N*, *Step N · #2*… Caption Mode is not used meanwhile.
- **One random prompt per preview** — each round makes a single image, with one of your prompts chosen at random. Previews then take as long as with one prompt.
- The trigger word is added in front of each prompt, as in the captions. A settings file from before, with Caption Mode = Custom prompt, opens as 1 prompt.
- **Each preview keeps its prompt.** Click a preview: under its name you see the prompt it was made with, your own or the dataset caption. It is stored inside the PNG (and in a `.txt` next to video and audio previews), so it travels with the file.

**When they are encoded.** Pre-Cache encodes the prompts on the GPU with the rest of the texts. If you change them with **Save JSON**, only the prompts that changed are encoded, in one process: on the GPU when nothing is running, on the CPU while training (it does not touch the training's VRAM; about a minute). The trainer switches to each prompt when it is ready; until then the previews use the ones that are, or the dataset captions. The console lists the prompts and marks with `...` the ones not encoded yet. YuE 2 takes your prompts as lyrics: nothing is encoded, the trainer reads them directly.

**LTX 2.3, LTX 2.5, MiniMax-H3 and MiniMax-H3 Image** encode them in Pre-Cache only: their text encoders (Gemma, MiniMax) are too large to load on the CPU next to a training. After changing a prompt, run Pre-Cache again (it skips the images already cached). If a training is running, the console says which prompts are not encoded and the previews go on with the others. MiniMax-H3 Image uses your prompts for image LoRAs; for edit LoRAs its previews keep using the dataset pairs.

**Edit trainers.** The prompts are the instructions, applied to the preview's reference image(s) (**Edit Preview Image** or **Edit Preview Reference Images**; empty = the "before" of the first pair). Changing the images re-encodes them and every prompt, because Qwen-Image and MOSS-Image show them to the text encoder too.

- In the trainers with a list of reference images (Qwen-Image 2.1, Qwen-Image 2512 / Edit 2511, FLUX.2 Klein 9B, FLUX.3 Image Klein, MOSS-Image, Ideogram 4.6), by default all the images are `<image1>`, `<image2>`… of the same edit, for every prompt: the output follows image 1, and image 2 only matters if the prompt names it (*put the jacket of `<image2>` on the person of `<image1>`*).
- **One image per prompt** makes each prompt edit its own image instead: prompt 1 → image 1, prompt 2 → image 2… (with fewer images than prompts they start over). Each image is used at full preview size. Use it to see the effect on several photos in one round, ideally photos that are not in the dataset.

---

## 🎛️ LoRA options: rsLoRA, LoRA+, DoRA and LoKr

Under **LoRA Rank / Alpha**, the trainers have extra checkboxes. They change **how** the LoRA learns, so they are fixed for the whole training (to change them, *Delete Training* and start again; the pre-cache is reused).

| Option | What it does | Trainers |
| :--- | :--- | :--- |
| **rsLoRA** | Scales the LoRA by `alpha/√rank` instead of `alpha/rank`, so high ranks keep learning. Ticking it lowers alpha to keep the same strength. | Z-Image, FLUX.2 Klein 9B, Qwen-Image 2.1, Qwen-Image 2512, Krea 2, Anima, Ideogram 4, Ideogram 4.6, ERNIE-Image, MOSS-Image, SDXL, LTX-2.3, MiniMax-H3 |
| **LoRA+** | The `B` matrix of every layer learns 16× faster than `A`: usually the same quality in fewer steps. Lower the LR if it burns early. | same as rsLoRA |
| **DoRA** | Each layer also learns the size (magnitude) of every output row, apart from its direction, which is the usual LoRA. It often follows the dataset more closely at the same rank. Every step is slower and uses some more VRAM, because the 4-bit weight of each layer is unpacked to measure it. Works with rsLoRA and LoRA+. | Z-Image, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Krea 2, Qwen-Image 2.1, Qwen-Image 2512, Ming-Image, MOSS-Image, Anima, Wan 2.2, ERNIE-Image, Fibo 2.0, Ideogram 4, Ideogram 4.6, SDXL, LTX 2.3, LTX 2.5, Boogu |
| **NormFix** (with DoRA, on by default) | Saves the `dora_scale` with the row sizes of the original model instead of those of the 4-bit copy it trains on. ComfyUI measures them on the model it loads, and the 4-bit copy is off by more than what DoRA learns: without NormFix a DoRA can lose the likeness in ComfyUI even when the previews look right. Only the saved file changes, not the training. The sizes come from `dora_norms.safetensors` in the NF4 model folder, downloaded before training when it is missing (SDXL and Anima take them from the original weights when loading). | every DoRA trainer |
| **LoKr** + **Factor** | Replaces LoRA with a Kronecker product (LyCORIS). Much smaller files (~3 MB instead of ~40 MB at rank 8), good for characters with small datasets, more sensitive to the LR. rsLoRA, LoRA+ and DoRA turn off. | Z-Image, FLUX.2 Klein 9B, Qwen-Image 2.1, Krea 2, Anima, ERNIE-Image, MOSS-Image |

- The exported file is a **standard LoRA / LyCORIS file** that ComfyUI and Forge load as usual (with rsLoRA, the alpha is converted so it acts exactly as trained; with DoRA, every layer carries a `dora_scale`, stored the way ComfyUI applies it).
- **Send to Models** and **⬇ Download LoRA** add **`_rs`**, **`_plus`**, **`_dora`** or **`_lokr`** to the name, taken from the file's own metadata, so you always know how it was trained. The *Final LoRA Filename* field shows the suffix as you tick the boxes.
- No extra VRAM with rsLoRA, LoRA+ or LoKr: LoKr never builds the full weight matrix, and the other two only change the scaling and the optimizer. DoRA is the exception: slower steps and some more VRAM.
- **Testing a DoRA in ComfyUI:** use a full caption like the ones in your dataset. A very short prompt with a high CFG and a long negative loses the likeness with a DoRA and with a plain LoRA alike.

**Which one to use.** All of them are optional: with no box ticked the trainer works exactly as before. Train the same dataset with the same steps, seed and LR to compare them; the pre-cache is shared, so only *Delete Training* is needed between runs.

| Mode | Boxes | When it helps | Starting point | Name suffix |
| :--- | :--- | :--- | :--- | :--- |
| **LoRA** (default) | none | Everything: the safe choice | The trainer's defaults | — |
| **rsLoRA** | rsLoRA | Higher ranks (32-64) for styles or many concepts: with plain LoRA, raising the rank adds little | Rank 32; the alpha it sets for you (≈ alpha/√rank) | `_rs` |
| **LoRA+** | LoRA+ | Reaching the same result in fewer steps | Same LR; check the intermediate checkpoints, and lower the LR if it burns early | `_plus` |
| **rsLoRA + LoRA+** | both | The two together: stable high ranks that also learn faster. They do not conflict: one changes the scaling, the other the optimizer | Rank 32, the alpha rsLoRA sets, and an LR about 2× lower than usual, because both make the training stronger | `_rs_plus` |
| **DoRA** | DoRA | Likeness that a plain LoRA does not reach at the same rank, when slower steps are acceptable. Can be combined with rsLoRA and LoRA+ | The trainer's defaults: same rank, alpha and LR as LoRA | `_dora` |
| **LoKr** | LoKr (+ Factor) | Characters and objects with small datasets, or when file size matters | Rank 8, alpha 8, factor 16, same LR as LoRA; factor 8 or a higher LR if it learns too little | `_lokr` |

### Optimizer

An **Optimizer** selector, above the LR Scheduler, chooses the algorithm that updates the LoRA weights. The default keeps each trainer's previous one: AdamW everywhere, AdamW 8-bit on Krea 2.

| Optimizer | What it does | Learning Rate |
| :--- | :--- | :--- |
| **AdamW** | The usual one, with its state in FP32 | The one you set |
| **AdamW 8-bit** | AdamW with its state in 8 bits (bitsandbytes): less VRAM, almost the same result | The one you set |
| **Prodigy** | Finds the learning rate on its own ([Prodigy](https://github.com/konstmish/prodigy), Mishchenko and Defazio, MIT) | Not used: the field is hidden |
| **Adafactor** | Less VRAM than AdamW (factored second moment, from transformers) | Similar to AdamW |

- **Prodigy** starts at a very low LR and raises it as it sees the training progress. With the noise of diffusion training it needs about **200-300 steps** to find it, so use it with **1000 steps or more**; in short trainings it does not get there. The LR Scheduler still shapes it: with `cosine` (warmup 50), once found it eases it down to the end. Tested on Z-Image with a character, 1300 steps: it found ~7.6e-4 at step 300, the curve brought it down to ~1e-4, the face likeness passed 50% before step 800 and the LoRA works perfectly in ComfyUI. The console and the loss chart show the LR it finds. **LoRA+** is not used with Prodigy (it needs the same LR for every weight; the console says so). It needs the `prodigyopt` package, which the updater installs.
- **Resuming with another optimizer** starts a new optimizer state (the console says so); the LoRA and the step are kept.
- The chosen optimizer is saved with the settings and in the LoRA metadata of ERNIE-Image (`ss_optimizer`).
- **Trainers:** every one except LTX 2.3, LTX 2.5, MiniMax-H3 (video) and Boogu, which keep their own optimizer.

### LR scheduler

Every trainer has an **LR Scheduler** selector under the learning rate, with **Warmup Steps** (and **Cycles** for restarts). The default keeps each trainer's previous behaviour: `cosine` everywhere, `constant_with_warmup` on MiniMax H3.

| Scheduler | What it does |
| :--- | :--- |
| `cosine` | Rises during the warmup, then eases down to 10% of the LR |
| `constant` | The same LR from the first step to the last (no warmup), like the Civitai trainer |
| `constant_with_warmup` | Rises during the warmup, then stays at the LR |
| `linear` | Rises during the warmup, then goes down in a straight line to 10% |
| `cosine_with_restarts` | Like `cosine`, but climbs back up and repeats the curve *Cycles* times; for long trainings |

With `constant` every checkpoint is trained equally hard, so stopping early gives the same result as a shorter training; the decaying ones usually leave cleaner final checkpoints.

The chosen scheduler is shown in the console summary when training starts and saved in the LoRA metadata (`ss_lr_scheduler`). It is read again on every start, so a resumed training continues with whatever is selected.

**Resuming with more steps.** The curve always covers the whole training, from step 0 to Total Steps. Train 1000 steps with `cosine` from 4e-4 to 4e-5, raise Total Steps to 2000 and resume: step 1001 sits half-way along the 2000-step curve, so the LR jumps back up to ~2.3e-4 and goes down again to 4e-5 at step 2000. To decide yourself where the second part starts, tick **New LR curve on resume** (under the LR Scheduler, off by default): when resuming, the curve starts again at that step, from the current Learning Rate down to its minimum at the last step, without warmup. In the same example, set the LR to 1e-4 and resume: the next 1000 steps go from 1e-4 to 1e-5. The console says it when resuming (`[LR] New LR curve on resume: a new curve starts at step 1000...`). The start step is kept in the project's output folder (`lr_curve.json`): resuming again with the same LR and Total Steps stays on that curve, with others a new one starts, and a new training starts from step 0 as always.

---

## 🌍 Languages

The launcher, every trainer interface and the console messages are available in **English, Español, Deutsch, Français, Português, Italiano, 日本語 and 한국어**. English is the default.

1. At the bottom of the launcher, pick a language in **🌍 Language**: the launcher switches at once, as a preview.
2. Press **💾 Save settings**. The choice is stored in `settings/ui.json` and applies to every trainer.
3. A trainer page that is already open changes after reloading it; the scripts (captioner, pre-cache, training) use the new language on their next run.

What stays in English on purpose:

- **Caption prompts and the captions themselves**, because that is the language the models were trained on.
- Technical names and log tags: settings such as `vram_budget_gb` or `max_seq_len`, markers such as `[NF4-TE]` or `[BACKFILL]`, model names and paths.
- The `.bat` and `.sh` windows of the installer, the updater and the launchers.

**Improving a translation.** Each language is one file, `GUI/locales/<code>.json` (`es`, `de`, `fr`, `pt`, `it`, `ja`, `ko`). The key is the English text and the value is its translation:

```json
{
  "Start Pre-Cache": "Iniciar Pre-Caché",
  "{n} images inside": "{n} imágenes dentro"
}
```

Keep every `{marker}` of the English text, in the same order when it has no name (`{}`). A text with no translation is shown in English, so nothing breaks while a translation is incomplete; edit the file, reload the page, and the change is there. The German, French, Portuguese, Italian, Japanese and Korean translations are first versions: if a term sounds wrong in your language, open an [issue](../../issues) or a pull request with the fix.

---

## 🖼️ Sharp previews in ComfyUI

Some of these models are slow to generate, so it pays to see where an image is going early on, while it is still sampling, and cancel it if it is not working. That needs a good preview, and ComfyUI's default one for Qwen-Image 2.1, Krea 2 and FLUX.2 is Latent2RGB, a blurry, blocky color projection.

My recommendation: **kijai's KJNodes** plus **AcademiaSD's tiny decoders (TAE)**. They show a real image at every step, in milliseconds and without loading the full VAE:

| Model | TAE | File |
| :--- | :--- | :--- |
| Qwen-Image 2.1 | [AcademiaSD/TAE-Qwen-Image-2.1](https://huggingface.co/AcademiaSD/TAE-Qwen-Image-2.1) | `TAEQwenImage21_AcademiaSD.safetensors` |
| Krea 2 | [AcademiaSD/TAE-Krea-2](https://huggingface.co/AcademiaSD/TAE-Krea-2) | `TAE_Krea2_AcademiaSD.safetensors` |
| FLUX.2 and Ideogram4 | [AcademiaSD/TAE_Flux2_AcademiaSD](https://huggingface.co/AcademiaSD/TAE_Flux2_AcademiaSD) | `TAE_Flux2_AcademiaSD.safetensors` |

1. Download the file to `ComfyUI/models/vae_approx/`.
2. Install [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) by kijai.
3. Add the **Model Preview Override** node between the model (with your LoRA) and the sampler, and pick the TAE in its `tiny_vae` input.

ComfyUI's built-in TAESD preview method does not load these files: use the KJNodes node. They are for previews only; the final image is still decoded with the real VAE.

## 👤 Face likeness in the previews

<p align="center">
  <img src="assets/likeness.jpg" alt="Face likeness on the training previews" width="900">
</p>

For character LoRAs: each preview gets a badge with how much its face looks like the person in the dataset, so you can see from which step the LoRA has learned the face and whether later steps keep it. The same % appears above each preview circle on the training chart, in 2D and 3D.

- **Off by default, nothing is downloaded.** Click **👤 Face likeness → Enable...** above the previews. A popup explains the terms and has two checkboxes: *I accept that I download and use these models under my own responsibility* and *I will not use them for commercial purposes*. **Download** is enabled only with both checked.
- It downloads InsightFace's `buffalo_l` (the SCRFD face detector and the ArcFace recognizer, ~280 MB, only those two files are kept) to `Models/FaceMatch-InsightFace/`, and installs `onnxruntime`. **The InsightFace pretrained models are licensed for non-commercial research purposes only**; the acceptance is saved in `settings/face_match.json`.
- It runs on the CPU of the machine with the trainer, so it uses no VRAM and works the same on Windows, Linux, macOS and RunPod, from any browser or phone.
- **Reference:** the largest face in each dataset image, averaged. **Likeness:** ArcFace cosine similarity of the preview's closest face to that reference, ×100. Real photos of the same person usually score above 50%; a different one, under 20-30%. Generated faces score lower: in the previews of a LoRA, 45% or more is a strong likeness. Green from 45%, amber from 30%, red below; *no face* when none is detected. Video previews are scored on their first frame.
- **Show %** hides or shows the badges in the gallery and the chart. Video previews (Wan 2.2, LTX-2.3) are not scored; YuE2 (audio) does not have it.

## 🧮 Final XY grid

When the training ends, the trainer makes the same image (same prompt and seed) with several checkpoints and LoRA strengths, and joins them into one image per prompt: **checkpoints in rows, strengths in columns**. One look shows when the LoRA learned the character or style, when it starts to overcook, and which strength to use in ComfyUI.

- **Turn it on** in **2b. Training Previews**, under Preview Size: **Final XY grid**, with **Checkpoints** (rows, 4 by default) and **Strengths** (columns, `0.75, 1.0, 1.25` by default, from 0 to 3; 0 is the model without the LoRA). Off by default, because it adds time at the end: one preview per image.
- **Checkpoints** are spread over the training: with 4 and 800 steps, steps 200, 400, 600 and the final one. The trainer keeps a small copy of the LoRA at those steps while it trains (in `xy_grid/snapshots`, about the size of the LoRA), even when they are not multiples of Save Every, so **turn it on before the training ends**. A new training in the same project deletes the copies of the previous one; resuming keeps them.
- **Prompts:** one grid per Custom Prompt or, without them, one with the caption of the first dataset image. Each image uses the same size, steps, CFG and seed as the previews (with Seed = 0, one random seed for the whole grid).
- **Strength works as in ComfyUI:** the weight becomes W + strength × ΔW, also with DoRA and LoKr.
- **Face likeness:** with [Face likeness](#-face-likeness-in-the-previews) installed, each image shows its % in the corner, with the colours of the gallery, and the console says which step and strength are the most alike for each prompt.
- The grids show above the previews (click one to open it full size) and are saved as `xy_grid_step_<N>_<prompt>.png` in the `xy_grid` folder of the output, with the prompt inside the PNG. If the grid fails (for example, out of VRAM), the console says so and the LoRA is already saved.
- **Trainers:** Z-Image, Anima, Anima 2.9B, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Qwen-Image 2.1, Qwen-Image 2512 / Edit 2511, Krea 2, Fibo 2.0, Ideogram 4, Ideogram 4.6, Ming-Image, MOSS-Image, ERNIE-Image, Boogu, SDXL and MiniMax-H3 Image. Not in the video and audio trainers (LTX 2.3, LTX 2.5, MiniMax-H3, Wan 2.2, YuE2).
- **Time:** checkpoints × strengths × prompts previews. With the defaults, 12 per prompt: about 1-2 minutes with a turbo LoRA (Z-Image, ~6 s per image at 4 steps), several minutes with 30-step previews.

## 🏆 Best checkpoint

When the training ends, the trainer tests several of the saved checkpoints and recommends one, so you don't have to compare them by eye.

- **Turn it on** in **2b. Training Previews**, under the Final XY grid: **Find the best checkpoint**, with **Checkpoints to test** (8 by default, from 2 to 16). It needs **Save Every**, because it chooses among the saved checkpoints: they are spread over the training (the closest saved step to Total·k/N), and the final LoRA is always tested. Off by default.
- **Test images:** 4 per checkpoint, with fixed seeds: 2 prompts × 2 seeds (the first two Custom Prompts), or 1 prompt × 4 seeds with a single Custom Prompt or, without them, the caption of the first dataset image. The same 4 are also made without the LoRA, as the reference.
- **Score:** three measures for each checkpoint.
  - **Likeness:** for characters, the [face likeness](#-face-likeness-in-the-previews) % to the dataset; for styles and objects, the SigLIP similarity to the dataset images. It chooses on its own: character mode when Face likeness is installed and at least half of the dataset has a face.
  - **Prompt adherence:** how well the images still follow the prompt (SigLIP), compared to the model without the LoRA. A LoRA that ignores the prompt loses points.
  - **Seed similarity:** if different seeds give almost the same image, the LoRA is overcooking. It loses points when this goes up.
- **Recommended:** the earliest checkpoint whose score is very close to the best one. Once the likeness stops going up, the earlier checkpoint is the least overcooked. It is copied as `<Model>_BEST_LoRA.safetensors` next to the other LoRAs (a new training replaces it).
- **Results:** a table above the previews with each checkpoint's scores, the recommended one highlighted, and **Send best to Models** to copy it to the export folder. A sheet with all the test images (`xy_grid_best_step_<N>.png`) shows with the grids, and the scores are saved in `xy_grid/best_checkpoint.json`. The console prints the same table.
- **Judge:** [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) (Apache 2.0, ~0.8 GB), downloaded the first time to `Models/SigLIP-base-patch16-224`. It runs on the GPU when there are more than 2 GB free, otherwise on the CPU.
- The score is a guide, not a verdict: look at the sheet before you choose. If the search fails, the console says so and the LoRA is already saved.
- **Trainers:** the same as the Final XY grid. **Time:** 4 previews per checkpoint plus 4 without the LoRA; with 8 checkpoints, 36 previews: about 4 minutes with a turbo LoRA, longer with 30-step previews.

The XY grids, the best checkpoint sheet and the preservation heatmaps open in a viewer inside the page (click the image for its actual size, Esc or click outside to close), not in a new browser tab, so they also work behind RunPod's proxy. Their panels sit side by side above the previews and fold with ▼ (remembered).

## 🔒 Output preservation

Keeps what the model already knows while the LoRA learns the trigger. Every step, the caption is also used with the trigger replaced by a **class word** (`mrrtsgrl, a woman in a white blouse…` → `woman, a woman in a white blouse…`), and the LoRA is penalised if it changes the model's output for it. The trigger learns the person, but *woman* stays the base model's woman: the LoRA does not leak into other people, overcooks less and mixes better with other LoRAs. It is the idea of the Differential Output Preservation of [ai-toolkit](https://github.com/ostris/ai-toolkit) (ostris), reimplemented here.

- **Turn it on** under the LR Scheduler: **Output preservation**, with **Class word** (`woman`, `man`, `person`, `dog`, `style`…), **Strength** (0.5 by default) and **Every N steps** (1). Off by default. Without a class word it is not used, and the hint says so.
- **Cost:** two extra passes of the model per step (one without the LoRA, one with it): about **2.2x slower** with Every N steps 1, ~1.6x with 2. The class prompts are encoded with the trainer's own text encoder before the training starts (in the pre-cache folder, `*_dop_*`; only the ones that changed), so the pre-cache does not need to be run again.
- **Tested on Z-Image** with a character (AdamW 4e-4, cosine, about 800 steps): good likeness with Custom Prompts, while *woman* without the trigger stays the base model. With Strength 1.0, or with Prodigy (it picks a much lower LR because the preservation pulls towards the base model), the likeness stayed low: use a fixed learning rate.
- **Captions matter:** if the captions describe the person (hair, eyes, skin, age…), that description is what the class prompt keeps as the base model, and the trigger alone has to carry the identity. Use the **Character** caption type in the captioner (below): short captions with only what changes between photos.
- **Preservation heatmap** (next to Every N steps): every 100 steps, a heatmap over a dataset image of where the LoRA still changes the base model when the prompt has the class word. Normally the face, the eyes, the lips and the hair; if the background or the clothes light up, the LoRA is learning things from the dataset it should not. They show in their own panel above the previews and as markers (small orange squares) on the Training Chart; the console prints the preservation loss at the same time.
- **Trainers:** Z-Image, Anima, Anima 2.9B, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Qwen-Image 2.1, Qwen-Image 2512, Krea 2, Fibo 2.0 (the trigger goes inside the JSON caption), Ideogram 4, Ideogram 4.6, Ming-Image, MOSS-Image, ERNIE-Image and SDXL. Text-to-image LoRAs only: with an edit LoRA it is turned off and the console says so. Not in Boogu, MiniMax-H3 Image, or the video and audio trainers. If the extra pass runs out of VRAM, that step skips it and the console says so (use Every N steps 2 or more block swap).

### Caption type: General / Character

Next to the captioner prompt of the image trainers, **General** is the usual long description (appearance, hair, clothing, pose, background, lighting), for styles and objects. **Character** writes short captions (one or two sentences) **without the person's fixed traits** (face, hair, eyes, skin, age), only what changes between photos (clothing, pose, expression, framing, background, lighting), and calls the person *a woman* / *a man* / *a person*. The trigger then learns the identity, the LoRA looks like the person with any prompt, and it matches the class word of Output preservation. It only changes the prompt text, which you can still edit.

## 🎯 Masked loss

The LoRA learns the subject, not the backgrounds of the dataset. Before the training starts, [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet_lite) (lite, MIT, about 0.2 GB, downloaded the first time to `Models/BiRefNet-lite`) cuts out the subject of every image (a person, an object...), and the loss weighs **1 on the subject** and the **Background weight** elsewhere. Useful with small datasets, studio backgrounds that repeat, or when the LoRA brings the dataset's backgrounds into every image.

- **Turn it on** under the LR Scheduler: **Masked loss (subject)**, with **Background weight** (0.1 by default, from 0 to 1). The background is not ignored completely: with 0 the LoRA can leave halos or odd backgrounds; higher learns more of the setting (light, mood). The loss is normalised by the weights, so the learning rate means the same as without the mask.
- **The masks** are made with the same crop as the pre-cache, at the resolution of each latent, and saved in the pre-cache folder (`*_submask.pt`): only the images that change are made again, so the pre-cache does not need to be run again. It takes about a second per image and ~80 MB of VRAM, before the model loads. **Subject masks**, above the previews, shows a sheet with all of them (bright: what the LoRA learns; dark blue: background); click it to open it full size. The console says how much of the image the subject covers on average.
- It does not slow the training down, and it combines with Output preservation.
- **Trainers:** the same as Output preservation (Z-Image, Anima, Anima 2.9B, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Qwen-Image 2.1, Qwen-Image 2512, Krea 2, Fibo 2.0, Ideogram 4, Ideogram 4.6, Ming-Image, MOSS-Image, ERNIE-Image and SDXL). If an image of the dataset is not found (for example in edit pairs), that batch is trained without the mask.
- New libraries: `timm` and `kornia` (for BiRefNet); the updater installs them.

The option checkboxes under the LR Scheduler (New LR curve on resume, Output preservation, Masked loss) sit in two columns, with the fields of each option below them.

---

## 🪄 Settings assistant

**🪄 Suggest settings**, at the top of **2. Training Settings** in the image trainers, proposes the settings for what you are training. Choose what the LoRA learns (**Character**, **Style** or **Object**), check the number of images (it comes from the Dataset Manager) and, for a character, whether the person is a *woman*, a *man* or a *person*.

A table shows each setting now and suggested, with why; the ones that already match are greyed out. **Apply the ticked ones** changes only the ticked settings; they are saved when you start the training.

The suggestions start from **this trainer's own defaults**, so the learning rate of Z-Image (4e-4) is not the one of Anima (2e-5) or SDXL (1e-4). With gradient accumulation 4 (other values scale the steps):

| | Character | Style | Object |
| :--- | :--- | :--- | :--- |
| Total steps | 70 per image (600–2500) | 40 per image (1000–4000) | 60 per image (600–2000) |
| Learning rate | the model's default | 0.75 × the model's default | the model's default |
| Rank / alpha | the model's default | double (16–32) | the model's default |
| Masked loss | on | off | on |
| Caption type | Character | General | General |

Warmup is about 5% of the steps, and Save Every and Preview Every give about 10 checkpoints. For a character it also proposes Output preservation with the class word, unticked (it is about 2.2x slower). With Prodigy and fewer than 1000 steps it proposes AdamW, because Prodigy needs more steps to find the learning rate. Trainers: Z-Image, Anima, Anima 2.9B, FLUX.1 Dev, FLUX.2 Klein 9B, FLUX.3 Image Klein, Qwen-Image 2.1, Qwen-Image 2512, Krea 2, Fibo 2.0, Ideogram 4, Ming-Image, MOSS-Image, ERNIE-Image and SDXL.

## 🔍 Dataset analyzer

**🔍 Analyze**, in the Dataset Manager toolbar of every trainer (next to 🧬 Dataset Forge), checks the dataset before you train, so you don't spend an hour on a dataset with problems. It runs on the CPU, without loading any model, in a few seconds (checking the faces takes a few seconds per 10 images).

- **Images:** duplicates or almost identical ones (the LoRA sees them twice as often), blurry ones compared to the rest of the dataset, and small ones for the training resolution (under 512 or 768 px on the short side).
- **Faces** (with [Face likeness](#-face-likeness-in-the-previews) installed, in a character dataset): images without a face, with several faces, or that look much less like the rest (maybe another person).
- **Captions:** missing, without the trigger, long (more than 80 words, in a character dataset), almost identical between images, and **phrases repeated in almost every caption**. When they are fixed traits of the person (hair, eyes, skin, age…), the model ties them to those words and not to the trigger, and the LoRA looks less like the person with other prompts: the report says so and suggests the **Character** caption type. Repeated light, style or framing phrases show as information.
- The summary gives the number of images and captions, the sizes, the shapes (portrait, square, landscape) and the typical face likeness. Edit datasets (before/after pairs) skip the face and caption checks.

**Acting on the report.** The suggested changes come ticked, and **Apply changes** does them after a confirmation that lists them:

- **Take images out:** ✕ on any thumbnail (the second image of each duplicate pair comes ticked). They are not deleted: they move with their caption to the `_removed` subfolder of the dataset, where you can take them back from.
- **Add the trigger** at the start of the captions that do not have it.
- **Remove repeated fixed traits** from every caption, one checkbox per phrase. Only the trait goes, not the person: from *a young woman with long wavy blonde hair*, *long wavy blonde hair* goes and *a young woman* stays.
- **Use Character captions** switches the captioner to the Character type and takes you to its prompt (then *Redo Captions* with Overwrite); **Create the missing captions** writes only the ones that are missing.
- After applying, the Dataset Manager refreshes and the dataset is analysed again.

Click a thumbnail to open that image in the caption editor; when you close it you are back in the report. **📋**, next to Analyze, opens the last report of that dataset folder again without analysing (it is kept in the browser, also after a reload), with its number of warnings.

---

## 🧬 Dataset Forge

A character dataset from a few images, even just one: new outfits, places and framings that keep the face. Open it with **🧬 Dataset Forge** in the Dataset Manager toolbar of any image or video trainer; it opens in its own tab.

1. **Source and references:** a folder with a few photos of one adult person (it does not touch it). Click the ones to use as reference: up to 4 go into the model, the rest only help the likeness check.
2. **Analyze:** the shared Qwen3-VL-8B captioner writes the captions the references lack and a character sheet: woman / man and the features that do not change (age, hair, eyes, visible marks). Edit it if needed.
3. **Plan:** one line per image combining framing (half close-ups, 30% waist-up, 20% full body: the LoRA learns the face from close-ups), outfit, place (half indoors, half outdoors), light, angle and expression, without repeating outfits or places until they run out. Edit, add or delete lines; **🎲 New plan** makes another one.
4. **Generate:** the model gets the references and each line, with a new pose and expression for every image:
   - **FLUX.3 Klein** (default, NF4). The most natural images: clean anatomy, new poses and the framing of the plan. **Fast** quality (default): NoiseToNova's turbo LoRA (PDD), 4 or 8 steps (about 12 or 25 s per image), with higher likeness but a more made-up, contrasted look. **Best**: 12 to 50 steps with CFG 3.5 (16 steps about 85 s, 28 about 2.5 min), softer and more natural. **Steps** picks the count. **FLUX Kommunity License:** non-commercial use; commercial use of the images only for Qualifying Users (see the license).
   - **Fibo 2.0 Dev** (NF4, 30 steps, CFG 5, about 5 min per image). The highest likeness and clean anatomy, with a slightly more retouched look. **CC BY-NC 4.0: non-commercial use only.**
   - **Qwen-Image 2.1** (NF4, no CFG). High likeness, but bodies can be out of proportion and it tends to copy the pose of the reference. **Best** quality: 20 steps of the base model, clean anatomy, about 40-70 s per image. **Fast**: Viggle's turbo LoRA, 4 steps, about 20-30 s, but more deformed bodies. **Qwen Research License: non-commercial use only.**
   - **FLUX.2 Klein 9B** (NF4 with kalle07's turbo LoRA, 4 steps). Natural anatomy, but the face drifts more and it does not always follow the framing. **FLUX Non-Commercial License.**
   - **Qwen-Image-Edit-2511** (NF4 with lightx2v's Lightning LoRA, 4 steps, Apache 2.0). The only one for commercial use, but it drifts most from the face: expect a lower minimum likeness.

   With two references of the same woman (65% minimum), averages in our test: Fibo 2.0 71%, Qwen-Image 2.1 Best 68%, Fast 64%, FLUX.3 Klein Fast 67% (4 steps) / 64% (8), Best 58-60% (16-28 steps), FLUX.2 Klein 55%, Edit-2511 about 50%. The likeness score is not everything: FLUX.3 Klein's images looked the most natural and were judged closest by eye. For reference, real photos of her scored 61-78% against one reference.

   Every image is checked with the [face likeness](#-face-likeness-in-the-previews): under the minimum (60% by default) it is tried again with another seed, and if it still does not reach it, it goes to `_rejected`. It needs a checkbox confirming you have the right or the person's permission to use their images.
5. **📂 Use in Dataset Manager** sets the new folder as the trainer's dataset: references and generated images, each with its `.txt`.

- **Captions:** the trigger plus the line of the plan (*close-up portrait of a woman, head and shoulders, wearing a black leather jacket, in a coffee shop...*). The fixed features go into the instruction for the model but not into the caption, so the trigger learns the identity.
- **Output:** a new folder (by default `<source>_forge`), never the source. GPU job: it does not start while a training, pre-cache or caption job is running, and they see it as busy.
- **Models:** the same folders as their trainers, downloaded the first time if the trainer has not done it: `Models/FLUX.3-Image-Klein_NF4` (~12 GB, plus the PDD turbo LoRA in `LoRAs`, ~1.2 GB), `Models/Fibo2_Dev-NF4` (`transformer`, `text_encoder_BF16`; ~13 GB), `Models/Qwen-Image21-NF4` (`transformer`, `text_encoder_BF16`, the Viggle turbo LoRA; ~22 GB), `Models/FLUX.2-Klein-9B_NF4` (~9 GB) or `Models/Qwen-Image-2512-NF4` (`transformer_edit`, `text_encoder_BF16`, the Edit-2511 Lightning LoRA; ~27 GB). The BF16 text encoders are split between GPU and RAM; the transformers of FLUX.3 Klein (5.5B), Fibo 2.0, 2.1 (7B) and Klein (9B) fit in the GPU and the 20B of 2511 uses BlockSwap.
- **Two references are better than one:** the likeness check averages them, and the model sees more of the face.
- Without face likeness installed, the images are kept without checking the likeness.

## 🧪 The trainers

> ⚠️ **About the default settings:** the tests were made to check that every training works, not to find the best performance or quality. Run your own tests with different settings (steps, learning rate, rank, resolution, captions) to improve the quality of your LoRAs.

All times were measured on an RTX 5080 16 GB.

### Fibo 2.0 — image and edit LoRAs (BRIA)

> **New and experimental:** full runs (pre-cache, training, previews, edit mode, resume) verified on Fibo 2.0 Dev. It works, but it is young: the defaults will move as more people test it.

- **Normal LoRAs** (characters, objects, styles): one image + one caption each.
- **Edit LoRAs**: pairs named `name_before.png` / `name_after.png` plus the instruction in `name.txt` (for example `replace the jacket with a red leather one`). Choose **LoRA Type → Edit**. The before image goes through the text encoder with the instruction and, as a clean latent, conditions the generation as context tokens; the loss is computed only on the "after".
- **The model:** `briaai/Fibo-2.0-dev`, the full non-distilled base (8.1 B, flow matching on the FLUX.2 VAE, Qwen3-VL-4B as text encoder). Its licence is **CC BY-NC 4.0**: non-commercial use only. The NF4 build is downloaded from `AcademiaSD/Fibo-2.0-NF4-for-LoRA-Training` the first time (the transformer in NF4 and the text encoder in BF16, INT8 or NF4); to build it yourself from the diffusers folder, run `tools/fibo2/5_conversor_Fibo2_NF4.py` once with the folder as `Fibo2_Dev-Raw/`. The conversion needs diffusers with `BriaFibo2Pipeline` (merged upstream): run `Update_LoRAlab-TrainerStudio.bat` first.
- **NF4:** the attention, MLP and cross-attention of the 44 blocks are quantized (342 layers); the perceptor that turns the caption into gist tokens, the modulation of every block and the input/output layers stay in BF16 (73 layers), because quantizing them puts noise in the text path. The transformer is 5.2 GB in VRAM instead of 16 GB.
- **Text encoder for the pre-cache:** Qwen3-VL-4B, the model's own — **NF4 (~2.7 GB, default)**, INT8, BF16 (9 GB+ VRAM) or BF16 with CPU offload (exact, any GPU). The pre-cache runs it once; the training never loads it.
- **Captions:** Fibo 2.0 was trained on structured JSON captions (VGL). A plain `.txt` also works (the pipeline reads it as a short description); for the best results drop a `<name>.json` next to the image with the structured caption — the pre-cache prefers the `.json` over the `.txt`, and the Dataset Manager shows and edits whichever one is there. A `text_render` entry is drawn and shown to the model exactly as in training, so the text of the image comes out right; above the noise level 0.9 the caption goes in without those drawings, as in the official recipe.
- **Recipe:** the one BRIA publishes in `fine_tuning/train_lora.py`: logit-normal noise with 10 % uniform, 10 % text dropout, 20 % context dropout in edit mode, AdamW (weight decay 0.01), gradient clip 1.0.
- **LoRA Targets:** *All* (default) trains all 415 linear layers, exactly the recipe BRIA used; *Blocks* trains only the attention and MLP of the 44 blocks.
- **Previews:** 30 steps / CFG 5, the model's own defaults, and a **Preview Size** (Training / 768 / 1024) to see the result at the size you will use in ComfyUI even if you train at 512. **Fast Previews** cuts the steps and the guidance: Fibo 2.0 Dev has no distilled LoRA (the "Edit Turbo" is another checkpoint), so the preview is about twice as fast but rougher.
- **The LoRA is exported for ComfyUI**, in the format its loader takes (`diffusion_model.<capa>.lora_A/lora_B` + `alpha`). ComfyUI runs its own repack of Fibo 2.0, where the attention, the MLP and the cross-attention are single fused matrices, so the layers that fuse are re-written as one LoRA of several times the rank: the applied change is exactly the same as in diffusers, but the file is about half again as big.
- **To convert a LoRA trained before this change** (with the `transformer.*` keys), without retraining: `python tools/fibo2/7_conversor_lora_comfyui.py <lora.safetensors>`. It rewrites the keys in place and keeps the metadata.
- **Technical notes:** [docs/README_Fibo2.md](docs/README_Fibo2.md).

- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. Measured with the 8 GB profile (rank 16, image LoRAs at 768²): 3.5 s/step and 5.3 GB of peak VRAM, against 3.2 s/step with everything in VRAM; DoRA fits too (5.9 s/step).

| Measured on an RTX 5080 16 GB, **Auto** profile (rank 8, LoRA Targets: all) | s/step | Peak VRAM |
| :--- | :--- | :--- |
| Image 512² | 2.0 | 8.7 GB |
| Image 1024² | 6.2 | 11.2 GB |
| Edit 512² | 3.1 | 9.9 GB |
| Edit 1024² | 14.9 | 15.9 GB |

The edit mode adds the tokens of the before image to the sequence, so edit LoRAs at 1024² need much more memory: on small cards train them at 512².

### Qwen-Image 2.1 — image and edit LoRAs

- **Normal LoRAs** (characters, objects, styles): one image + one caption each.
- **Edit LoRAs**: pairs named `name_before.png` / `name_after.png` plus the instruction in `name.txt` (for example `make it TOSTIOK style`). Choose **LoRA Type → Edit**. The "before" image goes through the text encoder with the instruction, like the ComfyUI `TextEncodeQwenImage21` node, and the loss is computed only on the "after".
- **Captioner:** Qwen3-VL-8B, the model's own text encoder in NF4 (~6 GB VRAM, ~11 s per image), with **Normal** and **Edit** modes. For a style or effect, one common instruction in every pair usually works better than one per pair.
- **Text encoder for the pre-cache:** BF16 with CPU offload (exact, any GPU, default), BF16 (16 GB+ VRAM), INT8 (~9 % error, 10 GB+) or NF4 (~24 % error, 6 GB+). With 8 GB of VRAM and 16 GB of RAM, choose NF4.
- **Previews:** 30 steps / CFG 3, or **Turbo** (Viggle Turbo LoRA, 4 steps / CFG 1: ~5 s instead of ~34 s). For edit LoRAs, pick a **before** image that is **not** in the dataset: it is the only way to see whether the effect generalizes.
- **LoRA Targets:** *Blocks* (attention + MLP of the 32 blocks, default) combines cleanly with the Turbo LoRA; *All* also trains the shared modulation and input/output layers.
- **Resolution → Original size (no resize):** the dataset images keep their size, only cropped to Multiple (at most 31 px). **Max Side** becomes **Auto (fits VRAM)**: Pre-Cache reads your GPU's VRAM and scales down only the images that would not fit in training, and lists them. On 16 GB (RTX 5080, batch 1) the limit is about 2.1 MP for edit LoRAs and 3.2 MP for normal ones; measured there, an edit pair at 1024² trains at ~10 s/step with 11.3 GB and at 1536² at ~20 s/step with 15.1 GB. In edit LoRAs the before images go up to 1 MP, as when generating: the text encoder reads them whole, and larger ones filled its VRAM. Images over ~2 MP are VAE-encoded in tiles.

| Verified starting point | Characters | Edits |
| :--- | :--- | :--- |
| Resolution | 512×512 | 512×512 |
| Rank / Alpha | 8 / 8 | 8 / 8 |
| Learning rate | 4e-4 | 4e-4 |
| Steps | 500 (~9 min 20 s) | 300 with 30 pairs (~9 min) |

8 GB cards train at 512² and 768² (previews switch to a tiled VAE decode at 768²). 768²: ~2.2 s/step, ~8.4 GB VRAM; 1024²: ~4.3 s/step.

### Qwen-Image 2512 / Edit 2511 — image and edit LoRAs

> **New:** full runs (pre-cache, training, previews, resume) verified on Qwen-Image-2512 and on Qwen-Image-Edit-2511 with an edit LoRA.

- One trainer, two models, chosen with **Base Model**: **Qwen-Image-2512** (`Qwen/Qwen-Image-2512`, text to image) and **Qwen-Image-Edit-2511** (`Qwen/Qwen-Image-Edit-2511`, editing). An edit LoRA (`name_before` / `name_after` pairs + instruction) always uses Edit-2511. Both are Apache 2.0, share the text encoder and the VAE, and only the transformer you train on is downloaded. They are separate fine-tunes of Qwen-Image (18-23 % apart in the weights), so a LoRA trained on one is not guaranteed to work on the other.
- The 20B transformer is **NF4** (9.9 GB instead of 40.9 GB), except the modulation of the first block, which stays in BF16: in 4 bits it leaves grain all over the image. **Blocks on GPU** keeps that many of the 60 blocks in VRAM and copies the rest from RAM one by one as they are used, while the next one is already being copied; `-1` picks the number from the free VRAM, the resolution and the rank. Each resident block costs ~0.17 GB and saves its copy time.
- The LoRA trains attention and MLP of the 60 blocks and is exported as `transformer.transformer_blocks.N.*` with `alpha`, which ComfyUI loads with the standard LoRA loader.
- **Edit:** the before image goes to the text encoder (~384², as in the official pipeline) and, as a clean latent at the size of the after image, behind the target in the image sequence; Edit-2511 gives those tokens timestep 0.
- **Text encoder (pre-cache only):** Qwen2.5-VL-7B in **BF16 CPU Offload** (default; exact), **BF16** (18+ GB), **INT8** (10+ GB) or **NF4** (6+ GB). The prompt is encoded with the official templates; in edit mode the before image gets its 3D MRoPE positions, as in ComfyUI.
- **Captioner** (Qwen3-VL-8B NF4, shared): descriptions in normal mode, imperative instructions in edit mode.
- **Previews:** 30 steps / CFG 4 with the official norm rescaling. Edit previews always use the preview reference image, with a negative that also sees it, as in the official pipeline. **Turbo LoRA (Fast Previews)** uses lightx2v's [Lightning 4-step LoRAs](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) (2512 and [Edit-2511](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)), with their shift 3 and no CFG.
- Default settings: 500 steps, LR 0.0002, cosine with 100 warmup steps, rank 16 / alpha 16.

| Measured on an RTX 5080, PCIe 3.0 x16 (rank 16, every block from RAM) | Peak VRAM | s/step |
| :--- | :--- | :--- |
| Image 512² | 3.0 GB | 2.2 |
| Image 1024² | 4.9 GB | 5.7 |
| Edit 512² | 3.6 GB | 2.9 |
| Edit 1024² | 7.6 GB | 14.1 |
| Image 512², all 60 blocks on GPU | 13 GB | 1.8 |

Copying the blocks from RAM costs little on a x16 slot (2.2 against 1.8 s/step at 512²); on a x4 slot or a riser it is several times slower.

### Boogu Image Edit 0.1 — edit LoRAs

> **New:** full runs (pre-cache, training, previews, stop and resume) verified with an edit dataset and with normal images.

- Trains on **Boogu-Image-0.1-Edit** (`Boogu/Boogu-Image-0.1-Edit`, Apache 2.0) with the training code of [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), which is part of the Studio's regular dependencies. The first Pre-Cache downloads the NF4 model once (~11 GB, [AcademiaSD/Boogu-Image-Edit-NF4-for-LoRA-Training](https://huggingface.co/AcademiaSD/Boogu-Image-Edit-NF4-for-LoRA-Training)): transformer and Qwen3-VL-8B text encoder in NF4, ~5 GB each.
- **Edit LoRAs:** each sample is `name_before.ext`, `name_after.ext` and `name.txt` (the instruction). The before image goes to the text encoder (~384²) and, as a clean latent at the same scale as the target, next to it in the image sequence, as ComfyUI's `TextEncodeBooguEdit` does. **Normal LoRAs** (one image + caption) also work.
- The LoRA trains the attention layers and is exported as `diffusion_model.*`, which ComfyUI's native Boogu support loads with the standard LoRA loader. rsLoRA, LoRA+ and LoKr are available.
- **Previews:** 30 steps / CFG 4 on the preview reference image; the negative is empty and does not see the image, as in ComfyUI.
- Default settings: 500 steps, LR 0.0002, cosine, rank 16 / alpha 16.
- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. DiffSynth loads the whole transformer first (~5 GB) and then parks what does not fit.

| Measured on an RTX 5080 (rank 16, edit, 512²) | |
| :--- | :--- |
| Training, **Auto** profile | ~2.1 s/step, ~7.8 GB (8.3 GB with previews) |
| Training, **8 GB** profile | ~2.8 s/step, 5.5 GB of peak VRAM, previews included |

### Krea 2 — image LoRAs for Krea 2 Raw and Turbo

- The 12B transformer is built directly from its **NF4** weights (no BF16 copy is ever downloaded or loaded).
- **From 8 GB of VRAM** with block swap, as in FLUX.1 and Klein 9B: **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit** under the LoRA options. Of its 28 blocks (5.7 GB), the ones that do not fit stay in RAM and come to the GPU just in time. Measured on an RTX 5080 (rank 16, same loss in every case):

  | | Resident blocks | Peak VRAM | Speed |
  | :--- | :--- | :--- | :--- |
  | ~640×416, Auto (16 GB) | 28 / 28 | 9.4 GB | 1.57 s/step |
  | ~640×416, 8 GB profile | 9 / 28 | 4.9 GB (5.2 GB with previews) | 2.10 s/step |
  | 1024², Auto (16 GB) | 28 / 28 | 11.6 GB | 5.97 s/step |
  | 1024², 12 GB profile | 18 / 28 | 8.0 GB | 6.8 s/step |
  | 1024², 8 GB profile | 0 / 28 | 4.2 GB | 6.9 s/step |

  DoRA, LoKr and the previews also train on the 8 GB profile.
- **Free CUDA cache after each update** (off by default, can change while training): hands the VRAM that PyTorch keeps reserved but unused back to the driver after every optimizer update. Turn it on if a training on Windows suddenly gets several times slower and Task Manager shows the trainer using shared GPU memory: the driver is spilling VRAM into RAM. A smaller VRAM Profile is the other fix, and you can also stop the spill in the NVIDIA Control Panel (**CUDA - Sysmem Fallback Policy → Prefer No Sysmem Fallback**): then a run that does not fit stops with an out-of-memory error instead of slowing down.
- **Captioner:** Qwen3-VL-4B, Krea 2's own text encoder (NF4, ~3.5 GB VRAM, no extra download).
- **Previews** with the Krea 2 Turbo LoRA (8 steps). A new custom preview prompt is encoded on the CPU without stopping the training.
- 8-bit AdamW, reentrant gradient checkpointing. The LoRA trains in FP32 and the model computes in BF16/FP16 (autocast); the file is exported in BF16.
- **Timestep Sampling** (can change while training): `krea2_shift` (default) is Krea 2's own noise-shift schedule, uniform and shifted by resolution toward high noise; `logit_normal` is the same shift on a logit-normal; `sigmoid` is a logit-normal without the shift, centered on mid noise; `style` leans toward low and mid noise, for fine texture and brushwork. In a 600-step character test, `krea2_shift` and `sigmoid` gave similar previews.
- Each epoch uses every image once, in shuffled batches of the same resolution bucket, so a bucket with one image is not seen as often as one with many.
- The exported LoRA works with Krea 2 Raw and Krea 2 Turbo and carries its alpha, so ComfyUI applies it at the same strength as the previews.

| Starting point | |
| :--- | :--- |
| Resolution | 512×512 (768×768 / 1024×1024 need more steps and VRAM) |
| Rank / Alpha | 16 / 32 |
| Learning rate | 3e-4 |
| Steps | 500–1000 at 512² (~1,500 at 768², ~2,000 at 1024²) |
| Time | 500 steps, 14 images, 512²: ~15 min (RTX 3060 12 GB: ~1 h 30 min) |

### Z-Image — image LoRAs for Z-Image and Z-Image-Turbo

- Trains on **Z-Image** (the undistilled base model, the one meant for fine-tuning). The LoRA has the same layers as **Z-Image-Turbo** and also loads there.
- The 6B transformer is built directly from its **NF4** weights, and the Qwen3-4B text encoder of the pre-cache is NF4 too: ~5.5 GB of VRAM while training at 512².
- **Captioner:** Qwen3-VL-8B NF4, shared with LTX-2.3 (~5.5 GB VRAM, ~10 s per image).
- **Previews:** 28 steps / CFG 5 (CFG as in ComfyUI: 1 = off), or **Turbo** with Alibaba PAI's **Z-Image-Fun-Lora-Distill** (made for Z-Image base, 4 steps / CFG 1, about 10 times faster; downloaded the first time, ~570 MB). **Preview Size** renders them at the training size or at 768 / 1024 with the same proportions, to see what you will get in ComfyUI even when training at 512 (1024 with Turbo: ~5 s, ~6.4 GB of VRAM).
- **LoRA Targets:** *Blocks* (attention + MLP of the 30 blocks and the 4 refiners, default) or *All*. ComfyUI loads the exported LoRA directly.
- **Steps count micro-steps:** with Grad Accum 4 the LoRA is updated once every 4 steps, so 1,500 steps are 375 updates. The likeness shows in the previews much earlier, but a 900-step LoRA still needed a strength of ~2.6 in ComfyUI.

| Verified starting point | |
| :--- | :--- |
| Resolution | 512×512 |
| Rank / Alpha | 8 / 8 |
| Learning rate | 4e-4 |
| Steps | 1,500 (14 images) |
| Time | ~0.9 s/step at 512²: ~23 min plus previews |
| LoRA strength in ComfyUI | **Z-Image: 1.0–1.5** · **Z-Image-Turbo: 1.5–2.5** |

### Ming-Image — image and edit LoRAs for transparent designs

> **New and experimental:** full runs (pre-cache, training, previews, edit mode, resume) verified on Ming-Image 0.1 Design. It works, but it is young: the defaults will move as more people test it.

- **Normal LoRAs**: one image + one caption each, in Ming-Image's own **Figma-style JSON** format. The captioner writes it for you.
- **Edit LoRAs**: pairs named `name_before.png` / `name_after.png` plus one instruction in `name.txt`. The model sees the before image and learns to produce the after.
- **The model:** `inclusionAI/Ming-Image-0.1-Design`, the Design variant, which generates the **alpha channel**: that is what makes the transparent designs. The NF4 build is published as `AcademiaSD/Ming-Image-NF4-for-LoRA-Training` (16.2 GB instead of ~49 GB).
- **The "text encoder" is a full MLLM**: BailingMoE-V2 (a Mixture-of-Transformers) plus a ViT, 10.3 B parameters, in NF4. It is asked for the conditioning with `image_gen_only_extract_hidden_states` and returns two tensors: the 256 scale tokens the DiT sees, and the direct LLM states.
- **VAE with alpha**: the VAE is RGBA, so the images are trained **with** their alpha channel; the opaque ones enter with alpha = 1.
- **Captioner:** the shared Qwen3-VL-8B-Instruct NF4, with **Normal** (the JSON caption) and **Edit** (one instruction per pair) modes. When the image really has an alpha channel it is told so, so it does not invent a background behind a transparent design.
- **Previews:** 12 steps / CFG 1.0, the official pipeline's `pos + cfg·(pos−neg)`, and up to **4 reference images** for the edit preview (`<image1>`, `<image2>`, …).
- **Live settings:** the changes saved with *Save JSON* while the training runs are applied on the next step, and the console says what changed.
- **Pre-Cache in 16 GB:** the MLLM skips the vocabulary logits it does not need and keeps its token table (157,184 × 2,048) in RAM, so it takes 10.4 GB of VRAM instead of 11.6 GB. Loading it peaks at 11.0 GB (12.3 GB for edit LoRAs), and the vision encoder stays in RAM for image LoRAs. On smaller cards the connector waits in RAM and comes to the GPU only for each prompt.

- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. Measured with the 8 GB profile at 1024² (rank 16): 5.2 s/step and 5.8 GB of peak VRAM, previews included, against 4.9 s/step with everything in VRAM.

Measured on an RTX 5080 16 GB with the **Auto** profile (rank 8, batch 1): **1024² → 12 s/step and 13.2 GB of peak VRAM**; **512² → 2.4 s/step and 7 GB of peak VRAM** (a real run of 960 steps at 512² averaged 1.3 s/step). The pre-cache proposes 768² by default.

The official image-edit task works at 1024: 512 and 768 are out of its distribution, so train edit LoRAs at 1024 if your card allows it.

### Anima — anime and illustration LoRAs

- **Anima** is a 2B anime / illustration model by CircleStone Labs and Comfy Org, built on NVIDIA Cosmos-Predict2. The trainer uses **Anima-Base**, the version its author recommends for LoRAs, downloaded from the official diffusers repository.
- **Model Precision:** *BF16* (full quality, ~5.6 GB of VRAM while training at 512²) or *NF4* (attention and MLP quantized when loading, ~3.1 GB at 512²: it fits **4 GB** cards). Images from the NF4 transformer look like the BF16 ones.
- The text goes through Qwen3-0.6B and Anima's **LLM adapter** in the pre-cache. The adapter is **never trained**, as the author advises: it holds a lot of the model's knowledge and degrades easily.
- **Captioner:** Qwen3-VL-8B NF4, shared with LTX-2.3 and Z-Image, with two styles: **natural language** or **Danbooru tags** (lowercase, spaces instead of underscores). Anima was trained on both.
- **Previews:** 30 steps / CFG 4 with the author's recommended negative prompt, and **Preview Size** as in Z-Image.
- The LoRA is exported with Anima's own layer names (`diffusion_model.blocks.N.self_attn.q_proj`…), which ComfyUI loads directly.

| Starting point (author's recommendation) | |
| :--- | :--- |
| Resolution | 768×768 (Anima works from 512² to 1536²) |
| Rank / Alpha | 32 / 32 |
| Learning rate | 2e-5 |
| Speed | ~0.65 s/step at 512² in BF16, ~0.8 s/step in NF4 (under 4 GB of VRAM); ~1.6 s/step at 1024² in BF16 |

### Anima 2.9B — anime and illustration LoRAs on the 40-block Anima

- **Anima-2.9B** (by Gazingstars123) is Anima-Base with **40 blocks instead of 28**: the 12 new blocks are copies of their neighbours, trained on about 1.7 M more anime and illustration images. In this **preview v1** only the new blocks have been trained. Same width, VAE and Qwen3-0.6B text encoder as Anima, but its own **LLM adapter**.
- It is a **separate trainer** with its own launcher card, settings, cache (`cached_data_anima29b_*`) and outputs (`anima29b_lora_output_*`), so its caches and checkpoints never mix with Anima's. It shares the code of the Anima trainer: the interface, the captioner, the previews and the LoRA options are the same.
- The model is the diffusers version `v2ray/Anima-2.9B-preview-v1-diffusers` (the one OneTrainer recommends), downloaded to `Models/Anima-2.9B` on the first pre-cache (~7.3 GB).
- **A LoRA for Anima does not work on Anima 2.9B, nor the other way round:** the new blocks are interleaved (2, 5, 8…), so the original blocks change index. Load the LoRA in ComfyUI with the Anima 2.9B model. According to its model card, ComfyUI supports it natively from version 0.33.1; older versions need its custom node.
- **Model Precision:** *BF16* (~5.2 GB for the transformer) or *NF4* (~1.7 GB): with NF4 a character LoRA at 512² trained in **under 6 GB of VRAM**.

| Default settings (a tested character LoRA) | |
| :--- | :--- |
| Resolution | 512×512, Max Side 1024 |
| Precision | NF4 |
| Rank / Alpha | 16 / 16 |
| Learning rate | 2e-5, cosine, 50 warmup steps |
| Steps | 800 (batch 1, Grad Accum 4) |
| Previews | every 50 steps, random caption, 768 area at 16:9 |

### FLUX.1 Dev — image LoRAs

- Trains on **FLUX.1 [dev]** (11.9B) in **NF4**. The first run downloads `diffusers/FLUX.1-dev-bnb-4bit`, which is not gated and needs no token; the FLUX.1 [dev] license still applies.
- **Pre-cache:** the same caption goes to T5-XXL (NF4, the 512-token sequence) and to CLIP-L (the pooled vector). Training does not load either of them.
- **Train Guidance:** FLUX.1 dev takes guidance as an input. Training uses 1 by default; the setting is read when training starts.
- **Timesteps:** the resolution-dependent shift of the official pipeline.
- **Previews:** 28 steps / **Preview Guidance** 3.5 (the same input as ComfyUI's FluxGuidance node, with no negative pass). There is no turbo option.
- **Captioner:** Qwen3-VL-8B NF4, shared with Z-Image and FLUX.2 Klein 9B.
- **Defaults:** 512², 800 steps, rank / alpha 8 / 8, previews off (**Preview Every** 0).
- **Speed and VRAM** (RTX 5080, with previews, **Auto** profile): ~1.2 s/step and ~10 GB at 512², ~2.6 s/step and ~11 GB at 768² · pre-cache ~5 GB.
- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. Measured with the 8 GB profile at 512² (rank 16): 2.0 s/step and 5.0 GB of peak VRAM, against 1.55 s/step with everything in VRAM; DoRA fits too (3.8 s/step).
- **LoRA Targets:** *Blocks* (attention + MLP of the 19 double and 38 single blocks, default) or *All*. The LoRA is exported in diffusers format, which ComfyUI maps to FLUX.1's layers.
- `tools/flux1/5_conversor_Flux1_NF4.py` is optional: it builds your own NF4 cache from the gated official repo (accept the license on Hugging Face first).

### FLUX.2 Klein 9B — image and edit LoRAs

- Trains on **FLUX.2 [klein] Base 9B** (the undistilled model, the one meant for fine-tuning). The LoRA also loads on the distilled **FLUX.2 [klein] 9B**; it is not compatible with the 4B models.
- The 9B transformer and the Qwen3-8B text encoder of the pre-cache are **NF4**: 8.8 GB to download instead of 34.7 GB.
- **Normal LoRAs** (characters, objects, styles) and **Edit LoRAs** with the same `name_before.png` / `name_after.png` pairs as Qwen-Image 2.1. Klein's text encoder only reads the instruction: the "before" goes to the transformer as a clean reference image, as in the official pipeline, and the loss is computed only on the "after".
- **Captioner:** Qwen3-VL-8B NF4, shared with LTX-2.3, Z-Image and Anima, with **Normal** and **Edit** modes.
- **Previews:** 28 steps / CFG 4, or **Turbo** with kalle07's Klein 9B turbo LoRA (4 steps / CFG 1; downloaded the first time, ~350 MB), and **Preview Size** as in Z-Image.
- **LoRA Targets:** *Blocks* (attention + MLP of the 8 double and 24 single blocks, default) or *All*. ComfyUI loads the exported LoRA directly.
- **From 8 GB of VRAM:** **VRAM Profile** (Auto / 8 / 10 / 12 / 16 / 24 / 32 GB) simulates a smaller card with a hard cap, and the blocks that do not fit wait in RAM or on disk (**Block Swap Storage**, with **RAM Limit**, as in LTX 2.5 and MiniMax-H3) and come to the GPU just in time. **Resident Blocks** -1 lets the plan decide. With DoRA at 1024² use the 10 GB profile or more; the console warns when a run does not fit. If a step still runs out of VRAM (many bucket sizes fragment it), 2 more blocks go to RAM and the step is repeated, as in MiniMax-H3.

| Verified starting point | |
| :--- | :--- |
| Resolution | 768×768 |
| Rank / Alpha | 16 / 16 |
| Learning rate | 3e-4 |
| Steps | 1,000 (14 images): the likeness shows from ~500, but in ComfyUI the 1,000-step LoRA looks better than the 600 and 700 ones |
| LoRA strength in ComfyUI | 1.0 for characters (1,000 steps) · 1.0–1.5 for edit LoRAs |
| Speed and VRAM, **Auto** profile (everything in VRAM) | 512²: ~1.5 s/step, ~8 GB · 768²: ~2.6 s/step, ~10 GB · edit at 512²: ~2.3 s/step, ~8 GB · edit at 768²: ~5.7 s/step, ~11 GB |
| 8 GB profile (RTX 5080, rank 16) | 768²: 2.2 s/step (2.0 with everything in VRAM), 6.5 GB peak · 1024²: 3.1 s/step (2.8), 5.8 GB · edit at 1024²: 10.7 s/step (10.0), 5.8 GB instead of 11.5 GB · DoRA at 768²: 3.6 s/step, 5.9 GB. Same losses as with everything in VRAM. Measured with 7 GiB for PyTorch; the profile also leaves out what your other apps use (with 1.3 GB open, 6.4 GiB: a 14-image dataset at 768² ran at 3.0 s/step, 6.0 GB peak) |

### FLUX.3 Image Klein — image and edit LoRAs

- Trains on **FLUX.3 Image Klein Base** (`black-forest-labs/flux-3-image-klein-base`, the undistilled model meant for fine-tuning). The LoRA also loads on the distilled Klein.
- The 5.5B transformer is **NF4** (3.1 GB instead of 11 GB); the Qwen3-VL-4B text encoder of the pre-cache stays in BF16 and, on small GPUs, the layers that do not fit run from RAM, as in Krea 2.
- **Normal LoRAs** and **Edit LoRAs** with `name_before` / `name_after` pairs: the "before" goes in through FLUX.3's own reference-image stream, clean, as in the official pipeline.
- Same recipe as the official diffusers Klein trainer: fixed timestep shift 6.93, velocity target, LoRA on attention + MLP of the image, text and single blocks (plus the reference blocks for edit LoRAs). The LoRA is exported with BFL's original layer names, which ComfyUI loads directly.
- **Captioner** (Qwen3-VL-8B NF4, shared) in **FLUX.3's own caption formats**, adapted from BFL's prompt-upsampler instructions: *Normal* (a detailed prose caption: medium, scene, lighting, frame-relative layout, subjects), *Normal + boxes* (the caption cites each element as `<person_1>` and ends with a JSON table `[{"id", "bbox", "desc"}]`), *Edit* (a detailed instruction that closes with everything else staying identical) and *Edit + boxes* (the instruction cites `<ref_image_0>` and each item, plus `[{"id", "from", "src_bbox", "tgt_bbox", "desc"}]`, the annotation format BFL trained editing on). Boxes are `[y_min, x_min, y_max, x_max]` on a 0-1000 grid; colors go in words (FLUX.3 has no hex palette, unlike Ideogram 4). For edit pairs the captioner sees the before **and** the after and is told which region changed, computed from the pixels.
- **Previews:** 28 steps / CFG 3.5 (there is no turbo LoRA for FLUX.3 yet).
- Needs diffusers with FLUX.3 support: `requirements.txt` pins it, so **Update_LoRAlab-TrainerStudio** installs it.

| Measured on an RTX 5080 | |
| :--- | :--- |
| Training | 512²: ~0.7 s/step, ~4.2 GB · 768²: ~2.1 s/step · 1024²: ~3.9 s/step, ~5.7 GB · edit at 768²: ~6 s/step (rank 16) |
| Previews | 1024², 28 steps with CFG: ~35 s, ~3.7 GB |
| Text encoder (pre-cache only) | ~8.3 GB in BF16; the part that does not fit in VRAM runs from RAM |

### MOSS-Image — image and edit LoRAs for MOSS-Image Base and SFT

- Trains on **MOSS-Image Base** (`OpenMOSS-Team/MOSS-Image-Base`, the model OpenMOSS publishes for LoRA training) or **MOSS-Image SFT** (`OpenMOSS-Team/MOSS-Image-SFT`, Base fine-tuned for quality), chosen with **Base Model**. Both share the text encoder and the VAE, so the same pre-cache works for either.
- The 5B single-stream transformer is **NF4** (3.1 GB instead of 10.2 GB). The LoRA trains attention (q, k, v, o) and MLP of the 42 blocks and is exported with the original layer names (`diffusion_model.layers.N.proj.*`), which ComfyUI (nightly, with native MOSS-Image support) loads with the standard LoRA loader.
- **Text encoder (pre-cache only):** Qwen3.5-9B, the same modes as Qwen-Image 2.1: **BF16 CPU Offload** (default; exact, the part that does not fit in VRAM runs from RAM), **BF16** (all on the GPU; what does not fit runs from RAM), **INT8** (~7-14 % error, 14+ GB) or **NF4** (~20-30 % error, 8+ GB). Error = relative difference of the embeddings against BF16, measured. Only the version you pick is downloaded. The token table (~1.9 GB) stays in RAM, and the vision encoder too for image LoRAs: on a 16 GB card the whole BF16 encoder fits on the GPU for image LoRAs [`e35de04`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/e35de04).
- Training recipe from OpenMOSS's technical report: velocity target, logit-normal noise sampling of their last pretraining stage (μ −1.09, s 0.95, cut at σ 0.95, 1 % uniform). The text encoder stays frozen, as they recommend.
- **Captioner** (Qwen3-VL-8B NF4, shared): detailed prose following OpenMOSS's own recaptioning guide, with any visible text copied exactly, in double quotes, and its layout described.
- **Previews:** 28 steps / CFG 3 with block 22 skipped in the negative branch, like the official pipeline. **Turbo LoRA (Fast Previews)** uses [darask0's 4-step adapter](https://huggingface.co/darask0/MOSS-Image_4-step_adapter_lora) (no CFG, ~1.2 GB, downloaded on first use). It is not a regular LoRA: it is added unmerged in FP32, with its own time embedding and its own "data-space" sampler, so it does not touch the LoRA being trained. It was distilled from SFT and also works on Base.
- Default settings: 500 steps, LR 0.0004, cosine with 100 warmup steps, rank 8 / alpha 8.
- **Edit LoRAs:** MOSS-Image cannot edit on its own; an edit LoRA teaches it, and yours trains on top of it, frozen. Choose **LoRA Type → Edit** and use `name_before.png` / `name_after.png` pairs with the instruction in `name.txt` (the captioner has an **Edit** mode). **Edit Base** picks the edit LoRA, downloaded on first use:
  - **armV5** (default): [akhaliq's MOSS-Image-Edit-HQ](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ) (~495 MB), trained on SFT with masks that keep the unedited parts of the image and with full scene captions. It follows ai-toolkit's layout: the "before" goes in as a clean reference up to 0.5 MP, and the text encoder also sees it (at 384×384, after "Picture 1:", as ComfyUI feeds it).
  - **armV4**: the previous version of MOSS-Image-Edit-HQ, used the same way.
  - **chinoll**: [chinoll's Moss-Image-Edit](https://huggingface.co/chinoll/Moss-Image-Edit) (~300 MB), the first one; the reference long side is scaled to 512 px and the instruction is encoded as plain text.

  Either way the reference goes in at timestep 0 with attention that only looks at the references. Changing the base needs Pre-Cache again. Previews edit the "before" of a pair or up to 4 reference images of your own. Train on **SFT**: both bases were trained on it.
- **Using an edit LoRA in ComfyUI** needs ComfyUI's own MOSS-Image edit support (recent ComfyUI): a LoRA loader and **Text Encode MOSS-Image Edit** (positive and negative, with the VAE and the image), with `edit_format` **ai-toolkit** for armV5 and armV4 or **Moss-Image-Edit** for chinoll. **Edit LoRA Export** gives you two choices. **Separate** (default) exports your LoRA alone: load it next to the edit base LoRA (at 1.0). **Fused** merges both into one LoRA (name ending in `_FUSED`) that you load alone; the merge concatenates the matrices, so it is exact. A LoKr can only be exported separately. **Recommended strength for your LoRA: 0.5 to 1.0**; lower it if the effect is too strong (in the fused file it also lowers the edit base).

| Measured on an RTX 5080 | |
| :--- | :--- |
| Training | 512², rank 8: ~1.0 s/step, under 6 GB · edit at 512²: ~1.8 s/step |
| Previews | 1024²: 28 steps with CFG ~43 s · Turbo, 4 steps ~4 s |
| Text encoder (pre-cache only) | BF16 ~17 GB (the part that does not fit in VRAM runs from RAM) · INT8 ~10 GB · NF4 ~6.5 GB |

### Ideogram 4 — image LoRAs

- Trains on the official **Ideogram 4 NF4** release (9.3B, diffusers). It is a single-stream transformer: text and image tokens share one sequence.
- **Captioner:** Qwen3-VL-8B NF4 (the same model as Ideogram's text encoder) writes Ideogram's native JSON caption with a **bounding box for every subject, object and piece of text** — the format Ideogram 4.5 and FLUX.3 Image will also use. A second **OCR pass** reads every sign with its box (in one pass the model misses many texts in busy scenes). **JSON detailed** also boxes each part of every person or animal (face, nose, ears, hands, legs...), each garment and accessory, for edit LoRAs. Captions are saved in the official format (key order, `[y1, x1, y2, x2]` boxes in 0–1000, no repeated elements) with the trigger word at the start of the description. **Natural language** is also available.
- **Use JSON for captions and preview prompts.** Ideogram 4 depends on its JSON format: in our tests a short plain prompt ("a woman with blonde hair in a green sweater reading in a library") gave odd crops or was blocked, while the same scene written as a JSON caption came out right. For the custom preview prompt, copy a caption from the dataset and edit it.
- **Previews:** 28 steps / CFG 7 with the last 3 steps at CFG 3, as in the official pipeline. Ideogram's guidance uses a second, **unconditional transformer** (4.3 GB): it is loaded only for the previews and moved to the GPU while each one runs, with less than 9.5 GB free (a 16 GB card with the **Auto** profile, or a smaller **VRAM Profile**) its blocks come to the GPU one by one and the training's blocks wait in RAM during the preview, so previews with CFG stay at ~11 GB at 1024² on a 16 GB card. **Preview Size** as in Z-Image.
- **Built-in safety filter:** Ideogram 4 was trained to output a grey "Image blocked by safety filter" image for some prompts (for example a woman at the beach). It is the model itself, not the trainer, and its license forbids circumventing it: change the preview prompt if it happens.
- **LoRA Targets:** *Blocks* (attention + MLP of the 34 blocks, default) or *All*. The LoRA is exported with ComfyUI's own layer names (q, k and v merged into `attention.qkv`), so ComfyUI loads it directly.
- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. Measured with the 8 GB profile at 1024² (rank 16): 7.5 s/step and 6.4 GB of peak VRAM with a CFG preview, against 6.5 s/step with everything in VRAM.

| Tested starting point | |
| :--- | :--- |
| Captions | Ideogram JSON |
| Resolution | 1024×1024 |
| Rank / Alpha | 16 / 16 |
| Learning rate | 3e-4 |
| Steps | 1,000 (14 images): the likeness shows from ~500 |
| LoRA strength in ComfyUI | 1.0 |
| Speed and VRAM, **Auto** profile | ~5.7 s/step (~1 h 35 min for 1,000 steps plus previews) and ~10 GB at 1024²; ~11 GB during previews with CFG on a 16 GB card |

### Ideogram 4.6 — image and edit LoRAs

- Trains on the official **Ideogram 4.6 dev NF4** release (9.3B). Like Ideogram 4 it is a single-stream transformer; ours gives the same output as Ideogram's code (difference 0.0, with and without reference images). It downloads from [AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training](https://huggingface.co/AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training), an unchanged copy of the official [ideogram-ai/Ideogram-4.6-dev-nf4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) without the license gate, so no Hugging Face token is needed. The [Ideogram Non-Commercial Model Agreement](https://huggingface.co/AcademiaSD/Ideogram-4.6-dev-NF4-for-LoRA-Training/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) still applies, also to the LoRAs you train.
- **Normal LoRAs** (characters, objects, styles): one image + one caption each, as plain text or Ideogram's JSON.
- **Edit LoRAs**: pairs named `name_before.png` / `name_after.png` plus the instruction in `name.txt`. Choose **LoRA Type → Edit**. The before goes into the transformer as reference tokens, as in the official pipeline, and the loss is computed only on the after. Up to 4 **Edit Preview Reference Images**; pick before images that are **not** in the dataset to see whether the effect generalizes.
- **Captioner:** Qwen3-VL-8B NF4, as in [Ideogram 4](#ideogram-4--image-loras): **JSON** (a box for every subject, object and text, plus the OCR pass), **JSON detailed** and **Natural language**. In edit mode, with a JSON style each pair gets Ideogram 4.6's official `instruction_caption` (what changes and what stays, in content and style), and with Natural a single sentence.
- **Previews:** without CFG, with the official 12-step schedule, so there is no unconditional transformer to load. Training samples the timesteps with Ideogram 4.6's own LoRA recipe, not Ideogram 4's.
- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras). **FP16** gives the same losses and previews as BF16, so **Auto** uses it on cards without BF16.
- **DoRA NormFix:** the export uses the row norms of the original BF16 weights (`dora_norms.safetensors`), downloaded the first time you train with DoRA.
- The LoRA is exported with ComfyUI's own layer names (`attention.qkv`, `attention.o`), as in Ideogram 4.

| Measured (RTX 5080) | |
| :--- | :--- |
| Normal LoRA, 512², everything in VRAM | 1.7 s/step, 9.1 GB peak |
| 8 GB profile with block swap and DoRA, 512² | 3.4 s/step, 4.8 GB peak |

### SDXL — Base, Pony, Illustrious, NoobAI, Juggernaut, RealVis or your own checkpoint

- **Base Model** picks what the LoRA is trained on. Each preset is downloaded the first time (~7 GB) into `Models/SDXL-Models/`:

  | Preset | Best for | Captions | Quality prefix (optional) · Preview CFG |
  | :--- | :--- | :--- | :--- |
  | SDXL Base 1.0 | general, realistic | natural | CFG 6 |
  | Juggernaut XI v11 | photorealistic | natural | CFG 5 |
  | RealVisXL V5.0 | photorealistic | natural | CFG 5 |
  | Pony Diffusion V6 XL | anime, cartoon, furry | tags | `score_9, score_8_up, score_7_up` · CFG 7 |
  | Illustrious XL v0.1 | anime | Danbooru tags | `masterpiece, best quality` · CFG 6 |
  | NoobAI-XL 1.1 | anime | Danbooru tags | `masterpiece, best quality, newest` · CFG 5 |
  | Custom checkpoint | any SDXL `.safetensors` (Juggernaut Ragnarok, WAI...) | either | CFG 6 |

  A LoRA works best on the model it was trained on and on models derived from it: train on Illustrious v0.1 for Illustrious-based checkpoints such as WAI or NoobAI.
- **Captioner:** Qwen3-VL-8B NF4 (shared), with **natural language** or **Danbooru tags**. Long captions are encoded in blocks of 75 tokens (up to 225), as kohya does.
- **Model Precision:** *BF16* or *NF4*, which quantizes the transformer blocks to 4 bits when loading and fits in a **4 GB GPU**. The first training run on a model saves its converted UNet in `Models/SDXL-Models/unet_cache/` (~5 GB on disk); from then on it loads with ~5.5 GB of RAM instead of ~14 GB.
- **Training:** the UNet with gradient checkpointing, noise prediction with Min-SNR weighting (γ = 5). **LoRA Targets:** *Blocks* (attention, MLP and projections of the transformer blocks, kohya's default) or *All* (+ the resnet convolutions, LoCon).
- **Quality prefix in captions** (Pony, Illustrious, NoobAI; off by default): puts the preset's prefix (`score_9, score_8_up, score_7_up` for Pony) before every caption and the preview prompt. Off, the previews show the LoRA alone; on, use the LoRA with that prefix in ComfyUI.
- **Previews:** Euler, 28 steps, with the preset's negative prompt. **Preview CFG 0** uses the preset's recommended value.
- The LoRA is exported in **kohya format** (`lora_unet_…`), which ComfyUI, Forge, A1111 and CivitAI load.
- **Grad Accum** multiplies the steps: with Grad Accum 4, 800 steps are only 200 LoRA updates. Style LoRAs on SDXL usually need around 1,000–3,000 updates.

| Tested on Pony (Greg Rutkowski style, 153 images) | BF16 | NF4 (low VRAM) |
| :--- | :--- | :--- |
| Resolution | 1024×1024 | 512×512 |
| Rank / Alpha | 16 / 16 | 8 / 8 |
| Steps / Grad Accum / LR | 1000 / 1 / 1e-4 | same (quality not yet compared) |
| Speed | ~1.1 s/step | ~1.5 s/step |
| VRAM | ~10.8 GB with the previews | ~3.5 GB, previews at 768² included |
| RAM | ~5.5 GB | ~5.5 GB |

The LoRA works at strength 0.8–1.2; at 2.0 it breaks anatomy.

### Wan 2.2 (T2V-A14B) — video and image LoRAs (high / low noise)

Wan 2.2 A14B splits the denoising steps between two 14B experts: **high noise** (the first steps, σ ≥ 0.875: layout and motion) and **low noise** (the rest: detail, faces, style). *Train Expert* picks which one learns:

- **Low noise**: enough for characters, objects and styles.
- **High noise**: for new motions, choreographies or camera moves.
- **Both** (default): one LoRA for each in the same run; the waiting expert stays in RAM and they swap on the GPU.

Each expert exports its own LoRA, named `_high_noise` / `_low_noise`. In ComfyUI each one goes on its own model.

- **Datasets:** images, video clips (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`) or a mix, each with its `.txt`. Clips are read at **16 fps** from their start, up to *Max Frames* (4k+1: 17, 33, 49, 81…); a shorter clip uses all it has.
- **Model:** the first run downloads each expert it needs already in NF4 (~7.6 GB) from `AcademiaSD/Wan22-T2V-A14B-NF4-for-LoRA-Training`. If that repo does not have it, it downloads the original **one shard at a time** (57 GB in FP32), converts it to NF4 and deletes the shard; if it stops, it continues from the next shard. The other expert is only downloaded when you train it.
- **Captioner:** Qwen3-VL-8B NF4 (shared with the other trainers), with one prompt for images and another for clips. Of each clip it sees only the part that is trained.
- **Pre-Cache:** the UMT5-XXL text encoder goes in BF16 (8.6 GB on the GPU; its 2 GB token table stays in RAM) and in NF4 below 14 GB of VRAM (3.8 GB). The VAE comes after it, never at the same time.
- **Activation Offload** (on by default) keeps the activations in RAM, and the checkpoint works in half blocks.
- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. Each expert has its own blocks in RAM or on disk: switching experts no longer moves a whole 14B model, so with both experts it is also faster than before (rank 16, images at 512², 8 GB profile: 3.0 s/step and 5.2 GB, against 7.0 s/step and 10.4 GB before).
- **Previews:** an image (1 frame) or an `.mp4`, generated with both experts like ComfyUI when the other one is converted. *Turbo LoRA* (on by default) uses Kijai's lightx2v distill LoRA: 12 steps at CFG 1, high noise for the first 4 and low noise for the rest, about 2 minutes for a 17-frame clip instead of 9. Previews are off until you set *Preview Every*.

| Default starting point | |
| :--- | :--- |
| Resolution | 832×480 (480p) |
| Max frames per clip | 17 (1 s at 16 fps) |
| Rank / Alpha | 8 / 8 |
| Learning rate | 1e-4 |
| Steps | 1000 |

| Measured on an RTX 5080 16 GB (low noise, rank 16, 480p) | s/step | Peak VRAM |
| :--- | ---: | ---: |
| Image, before block swap | ~3 | 10.0 GB |
| Clip, 17 frames, before block swap | ~18.5 | 12.0 GB |
| Clip, 33 frames, before block swap | ~43 | 14.3 GB |
| Clip, 17 frames, **8 GB** profile | ~22 | 5.2 GB (a 17-frame video preview: 5.7 GB) |

On Windows a sample that does not fit in VRAM is left out with a message instead of letting the driver spill into system RAM, where a step takes 30 times longer. More in [docs/README_Wan22.md](docs/README_Wan22.md).

### LTX 2.5 — image, video, video + audio and edit LoRAs

LTX-2.5 is LTX-2.3 with a retrained transformer and a new text encoder (Gemma 4); its VAEs and vocoder are the same. One trainer covers four kinds of LoRA, chosen in the Pre-Cache panel and in the dataset itself:

- **Image LoRAs** (characters, styles): images with their `.txt`.
- **Video LoRAs** (motion, effects, camera moves): clips (`.mp4`, `.mov`, `.mkv`, `.webm`) with their `.txt`, next to images if you want. Press **Prepare clips** first: every clip ends at 24 fps with an 8n+1 frame count (9, 17 … 121), stretching time slightly instead of cutting the end, where the payoff of an effect is. **Max Frames** (49 by default, ~2 s; 121 = 5 s) and **Video Area** (384 × 384 by default) set what is trained.
- **Video + audio LoRAs**: tick **Train Audio**. Clips with a track also train the sound (audio attention and audio↔video cross attention); mute clips train only the picture. Audio files (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`) can also go in the dataset, but training audio on its own is **experimental**. The captioner cannot hear: write the sound in the caption.
- **Edit IC-LoRAs**: **LoRA Type → Edit**, pairs `name_before` / `name_after` (images or clips) with the instruction in `name.txt`; Create Captions writes the instructions. The before goes to the model as a clean reference and only the after is learned, as Lightricks' IC-LoRAs. **Reference Downscale ×2** halves the reference side to save VRAM.
- **8 GB of VRAM**: the transformer blocks that do not fit stay in RAM and are brought in just in time (block swap). **VRAM Profile** plans for your card or simulates a smaller one with a hard cap. Measured on the 8 GB profile: pre-cache 6.0 GB, images 6.65 GB (~6.8 s/it), 49-frame clips with audio 6.75 GB (~7.2 s/it).
- **Previews**: images as `.png`; clips (or **Preview Frames**) as `.mp4` at 24 fps with the generated sound, never larger than the training clips.
- **Captioner:** Qwen3-VL-8B NF4, with separate prompts for images, clips and edit pairs.
- Downloads `AcademiaSD/LTX25-NF4-for-LoRA-Training` (26.3 GB) the first time. LoRAs use the official key names and load in ComfyUI.

| Default starting point | Images | Clips |
| :--- | :--- | :--- |
| Resolution | 768×768 | 384×384, 49–121 frames |
| Rank / Alpha | 32 / 32 | 32 / 32 |
| Learning rate | 1e-4 | 1e-4 |
| Steps | 800 | 1500 |

More in [docs/README_LTX25.md](docs/README_LTX25.md).

### LTX-2.3 — character and style LoRAs for the LTX video model

- Trains **LTX-2.3**. Its LoRAs usually load in LTX-2.5 too, since both models have the same layers and LoRA key names, but it does not train LTX-2.5: 2.5 retrains the transformer and uses another text encoder (Gemma 4 instead of Gemma 3).
- Trains from **images** (single frames) to teach a character or a style to the video model.
- The 22B transformer and the Gemma 3 text encoder come pre-quantized in NF4; the BF16 / FP32 originals are never downloaded (see the table above).
- **Pre-Cache in ~7 GB of VRAM:** Gemma 3's token table (~1.9 GB) stays in RAM, and the VAE encodes the images after all the texts, once the text encoder has left the GPU [`67b04fd`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/67b04fd).
- **Captioner:** Qwen3-VL-8B NF4 (~5.5 GB VRAM, ~13 s per image).
- Paged 8-bit AdamW and gradient checkpointing.
- **From 8 GB of VRAM:** **VRAM Profile**, **Resident Blocks**, **Block Swap Storage** and **RAM Limit**, as in [FLUX.2 Klein 9B](#flux2-klein-9b--image-and-edit-loras): the blocks that do not fit wait in RAM or on disk and come to the GPU just in time. Measured with the 8 GB profile at 768² (rank 16): 5.0 s/step and 5.2 GB of peak VRAM, the same speed as with everything in VRAM (11.1 GB).

| Default starting point | |
| :--- | :--- |
| Resolution | 768×768 |
| Rank / Alpha | 32 / 32 |
| Learning rate | 1e-4 |
| Steps | 800 |

### MiniMax-H3 — video, audio and RefMods

MiniMax-H3 is a 33B model that generates **video and audio together**. The official checkpoint is 498.5 GB; this trainer uses a 41 GB NF4 version and fits in 8 GB of VRAM with **block swap**.

- **Datasets:** images, video clips (`.mp4`, `.mov`, `.mkv`, `.webm`), audio (`.wav`, `.mp3`, `.flac`, `.m4a`) or a mix, each with its `.txt`. Images teach appearance; clips teach how something **changes over time**.
- **Prepare clips:** one button leaves every clip at **24 fps** with a valid **17n+5** frame count, stretching time slightly instead of cutting the end. Originals are kept in `_originals\`.
- **Captioner:** Qwen3-VL-4B (4-bit, ~4.2 GB VRAM, ~6 s per image), with one prompt per content type (image, video, audio).
- **VRAM profiles** for 32 / 24 / 16 / 12 / 10 / 8 GB cards size the block swap to your resolution and captions; choosing a smaller card than yours simulates it. Parked blocks can live in RAM, on disk (for 16 GB of RAM) or switch automatically.
- **RefMod:** encodes a few reference stills or clips into a file that ComfyUI's `MiniMaxH3ReferenceToVideo` node uses as a native reference. No training: seconds instead of hours.
- **Audio** as part of video clips trains well. **Audio-only training is still experimental:** past a point it degrades the video branch.
- **Pre-Cache** loads only what it needs: no vision tower for text-only prompts, and the audio VAE only after the texts and only for clips or audio (~13 GB of VRAM for the text encoder).
- fp32 LoRA and optimizer (8-bit optimizers lose the fine facial detail on this model), deterministic sampling across resumes, and a full log in `train_log.txt`.

| Verified starting point | Images | Video clips |
| :--- | :--- | :--- |
| Resolution | 576×576 | 192×192, 124 frames |
| Rank / Alpha | 16 / 16 | 8 / 8 |
| Learning rate | 2e-4 | 2e-4 |
| Steps | 600 (~37 min on 16 GB) | 600 (~1 h 10 min on 16 GB) |

Rank 16 matters for characters: with rank 8 the likeness is just as good, but the model starts ignoring the prompt (ask for a beach, get a bedroom). On an 8 GB card the same image run takes ~80 minutes instead of 37.

### MiniMax-H3 Image — image and edit LoRAs · ⚠ Experimental

> **New and experimental:** pre-cache, training, previews, edit mode and resume verified. The defaults come from the first run with good likeness and will move as more people test it.

MiniMax-H3-Image is the image model of the MiniMax-H3 family, **distilled to 6 steps** with one output head per step and no CFG. The trainer uses its NF4 build, downloaded the first time from `AcademiaSD/MiniMax-H3-Image-NF4-for-LoRA-Training` (~19 GB), plus the text encoder alone from the MiniMax-H3 NF4 repo (~18 GB).

- **Why an adapter:** plain flow matching on a distilled model turns the high-noise heads into the dataset's average (blotches). So the LoRA trains on MiniMax-H3-Image itself, one distilled step and its head at a time, with a frozen **de-distillation adapter** on top (`adapter/` in the NF4 repo, 489 MB, downloaded by itself). The adapter absorbs what training does to the distilled heads, so the LoRA learns only your subject. It is **not used when generating**: previews and ComfyUI run without it. **Adapter Strength** (default x1.5) sets how hard it pushes while training.
- **Normal LoRAs** (characters, objects, styles): one image + one caption each.
- **Edit LoRAs:** pairs `name_before.png` / `name_after.png` with the instruction in `name.txt`. Choose **LoRA Type → Edit** in the Pre-Cache panel. MiniMax-H3-Image edits on its own, and the pairs are packed the way its official pipeline does it:
  - the text encoder sees the before image as `Picture 1: ` plus a vision block (short edge 1024 px), followed by the instruction;
  - the DiT gets its latent as reference rows held at t = 0.999, and the loss is computed only on the after image.

  Write the instruction the way you will prompt it, for example `Edit <Picture 1>. Make it TOSTIOK style.` A trigger word is optional: an edit LoRA only acts when it is loaded. **Reference Size** sets how big the DiT sees the before image:
  - **Match** (default): the area of the after image, at the before image's own aspect;
  - **Native**: the official short edge of 1024 to 2048 px, closer to how the model was trained, but the reference can cost more tokens than the image itself.
- **Edit pre-cache on 16 GB:** the text encoder is 14.9 GB in NF4. The vision tower runs first, with the 50 language layers parked in RAM; then the language model runs with those features, with the token embedding table in RAM. About 0.7 s per pair instead of 30-46 s spilling into shared memory.
- **Previews:** always 6 steps at CFG 1, the distilled schedule, rendered by MiniMax-H3-Image with the LoRA being trained attached. **Preview Size** goes from 1024² (1 MP, fast) to 4096² (16.8 MP, native, very slow). **Preview LoRA Strength** works like the LoRA strength in ComfyUI and can be changed while training: the saved LoRAs do not change. Edit previews are saved as `before | after`.
- **VRAM:** the NF4 blocks live in RAM and are uploaded one by one. **Resident Blocks** keeps some of them on the GPU for speed; 0 picks them from your card, the resolution and the longest sequence. If a step comes close to the card's limit, training moves blocks back to RAM instead of spilling into shared memory. After 20 steps the log says how many more blocks would fit.
- **Face likeness:** the face match score of the previews is the quickest way to follow a character run (see [Face likeness in the previews](#-face-likeness-in-the-previews)). Previews use the dataset captions, so try new prompts in ComfyUI before judging a run.
- **The LoRA is exported for ComfyUI** (`diffusion_model.*`, with `qkv_proj` as [q; k; v], the layout ComfyUI loads). Load it with the standard LoRA loader on the MiniMax-H3-Image checkpoint.
- Default settings: 1500 steps, LR 4e-4, constant with 50 warmup steps, rank 16 / alpha 32, adapter x1.5, previews every 40 steps at 1024².

| Face dataset, 14 images at 768² (face match of the previews, average) | Steps 800-1200 | Steps 1200-1500 | Best |
| :--- | :--- | :--- | :--- |
| Rank 16 / alpha 16, LR 2e-4 | 33.9 % | 37.3 % | 46.5 % |
| Rank 16 / alpha 32, LR 4e-4 (**defaults**) | 35.0 % | 44.9 % | 53.6 % |
| Rank 8 / alpha 8, LR 4e-4, cosine, adapter x1.0 | — | — | 25.1 % |

With the defaults the likeness was still rising at step 1500 and the loss still falling: a longer run (1800-2000 steps) may give more.

Image and edit LoRAs do not cost the same: an edit sample also carries the before image, so each step takes about twice as long.

| Measured on an RTX 5080 16 GB, 768², rank 16 | Image LoRA (character, style, object) | Edit LoRA (before / after pairs) |
| :--- | :--- | :--- |
| Sequence | image only | ~2,200 tokens: vision block of the before image in the text + its reference latent + the after image |
| Resident blocks (auto) | 28 | 19 |
| Training | ~4.3 s/step | ~8.2 s/step |
| Preview at 1024² | ~17 s | ~24 s (`before \| after`) |
| 1500 steps + 37 previews | ~2 h | ~3 h 40 min |
| Pre-cache | text encoder NF4 14.9 GB | + ~2.4 s per pair for the vision tower and ~0.7 s per pair for the text |

The edit column comes from a 30-pair style run stopped at step 629 (1 h 32 min, already working) and is extrapolated to 1500 steps. The edit sequence is longer because the vision block of the reference rides in the text (~1,000-1,800 rows) and its latent adds as many rows as the image itself; 768² fits on 16 GB with Resident Blocks on 0.

---

### YuE2-3B — song LoRAs (voice AR + phrasing NAR) · ⚠ Experimental / Beta

> [!WARNING]
> **This trainer is experimental and in beta.** The settings below — defaults, "verified starting point", steps, rank and learning rates — are **not final** and should not be taken too seriously: they come from a handful of runs on one dataset. **Check every result by ear and keep adjusting it**; expect the recipe to change.

> [!IMPORTANT]
> **Real tests: the AR LoRA clones the singer's voice; the NAR LoRA does not.** To get an artist's voice, train the **`ar`** stage (or `both`) and load the AR LoRA in ComfyUI. A NAR LoRA alone changes how the codes are rendered, but the voice stays the base model's.

YuE2-3B (m-a-p) is a **Mixture-of-Transformers**: every one of its 28 blocks carries two complete routes — an **AR** causal route that generates the semantic codec tokens, and a **NAR** route that does flow matching on the 64-dim audio latent. This trainer keeps them apart: choose **`ar` (default), `nar`, or `both`** in Training Settings. Each stage exports its own LoRA and only touches its own branch; `both` runs NAR first, reloads the base model from disk, then runs AR.

- **Datasets:** songs (`.wav`, `.mp3`, `.flac`, …) with their lyrics in a `.txt` of the same name. The prepare pass re-encodes to **48 kHz stereo** and slices by silence into ≤30 s clips (`__cNN.wav`); a global `Style prompt` (and the optional `[Tags]`/`[Lyrics]` protocol) shapes every request.
- **Real-audio codes:** m-a-p has not released YuE2's audio-to-code tokenizer, so Pre-Cache uses the community one: MERT-v2-FullSong layer 20 → Mothersuperior's tokenizer head (`v5_30k`) → one semantic code per 40 ms latent frame (`<cache>/_realcodes_<clip>.pt`, ~2.8 GB VRAM, ~1.4 GB downloaded once). It gets about 1 code in 5 exactly right, but rendering those codes with the base NAR keeps the song's voice timbre, harmony and structure.
- **Stage = `nar`** — lyrics and phrasing: it renders the codes into audio. **In real tests it does not clone the voice**: the voice comes from the codes, which the AR writes. It learns the VAE-latent velocity seeing the text prefix **plus the clip's real codes**, the same context ComfyUI gives it, so the LoRA acts where ComfyUI generates. It is exported in ComfyUI's native layout (`diffusion_model.model.layers.N.self_attn.qkv_proj`, `mlp.gate_up_proj`…, q/k/v and gate/up fused losslessly): load it with **Load LoRA (model only)**.
- **Stage = `ar`** (default) — voice identity, vocal timbre, instruments and the sound of the artist. **This is the stage that clones the voice in real tests**: the AR writes the semantic codes, and the voice lives in those codes (cross-entropy on the clips' real codes). This is the stage of the community's artist LoRAs, mixed 50 % with the minted regularizer pack so a small dataset cannot collapse YuE2's token grammar. It memorizes the training songs past ~1500 steps.
- **Stage = `both`** — NAR first, then a fresh base model from disk for AR: two exports, `YuE2_FINAL_NAR_LoRA.safetensors` (ComfyUI layout) + `YuE2_FINAL_AR_LoRA.safetensors` (ComfyUI layout for the CLIP side, `text_encoders.model.layers.N.self_attn.qkv_proj`…). In ComfyUI, load the NAR LoRA on the model and the AR LoRA with **Load LoRA** (clip strength). There is no `_BOTH` file: the two stages load in different places, so they are always two LoRAs.
- **File names:** every LoRA carries its stage. In the output folder: `YuE2_AR_LoRA_step_N` / `YuE2_FINAL_AR_LoRA` and `YuE2_NAR_LoRA_step_N` / `YuE2_FINAL_NAR_LoRA` (older runs named the NAR `YuE2_LoRA_step_N` / `YuE2_FINAL_LoRA`; they are still recognised). **Send to Models** and **Download LoRA** add `_AR` or `_NAR` to your *Final LoRA Filename* (`yue2_lora_<project>_AR.safetensors`), read from the LoRA's own metadata; Send to Models exports the stage selected in *Training Stage*, and with `both` it exports the two files.
- **Previews** render short songs (codes → 32-step midpoint ODE → VAE decoder) as 48 kHz WAVs during training.
- **NF4:** a pre-quantized backbone (`YuE2-3B_NF4`, built with `tools/yue2/5_conversor_YuE2_NF4.py`) loads in ~5 s at 3.1 GB; only the attention+MLP of both branches are quantized — the latent bridges (`llm2vae`/`vae2llm`/`time_embedder`), layernorms, embeddings and heads stay BF16. Without the cache the trainer quantizes the raw model on the fly.

| Starting point (not final) | NAR (lyrics & phrasing) | AR (voice, timbre & sound) |
| :--- | :--- | :--- |
| Rank / Alpha | 16 / 16 | 8 / 8 |
| Learning rate | 3e-4 | 2e-4 |
| Steps | 1200 | 600 |
| VRAM (NF4, 30-32 s clips) | ~8 GB steady, peaks 8.7 GB | pending |

Measured on an RTX 5080 with the Agila dataset (91 clips, rank 16/16, lr 3e-4): the NF4 backbone loads in 3.1 GB and the run holds **~8 GB of VRAM with brief peaks to ~8.7 GB** (preview ODE + VAE decode and checkpoint saves) — everything fits comfortably under 9 GB on a 16 GB card. Loss went 1.18 → 1.08 in 300 steps and → 1.056 by step 1200, dropping slowly and cleanly; exact-step resume reproduced the schedule mid-run (step 301 continues the same warmup/cosine curve).

The NAR loss depends on the clips' latent amplitude (the latent is not normalized, std ≈ 1.07): ~2.3 at the start on short synthetic test clips, ~1.15 on real music (91 clips of a full album, 30–32 s). It falls slowly and cleanly: 1.18 → 1.08 in 300 steps and → 1.056 at 1200 (rank 16/16, lr 3e-4). Training holds **~8 GB of VRAM on a 16 GB card with the NF4 backbone** (brief peaks ~8.7 GB at preview decode and checkpoint save) and runs at ~0.4 s/step with 30 s clips; the BF16 backbone takes ~7.3 GB more of headroom (~1 s/step with 12 s clips). The initial AR CE is well below `ln(32768)` and drops steadily.

---

## ☁️ RunPod

No suitable GPU at home? Train in the cloud with the ready-made template:

<a href="https://console.runpod.io/deploy?template=lfxvtg5rrb&ref=jbvdshm0"><img src="https://img.shields.io/badge/Deploy%20on-RunPod-673ab7.svg?style=for-the-badge" alt="Deploy on RunPod"></a>

1. Pick a GPU (the template only allows machines with **CUDA 13**). 24 GB or more is comfortable; SDXL and Anima also train on 16 GB. Cheap cards cost around $0.25–0.50 per hour.
2. Keep the 100 GB volume: models, datasets and LoRAs are stored in `/workspace`.
3. Open **Logs → Container** and wait for `Open / Abre: https://<pod>-4990.proxy.runpod.net` (the first start takes a few minutes). Log in with user `loralab` and the password printed just above it, or set `LORALAB_PASSWORD` when deploying to choose your own.
4. Pick a trainer, upload your dataset with **⬆ Upload** (images and captions, or a `.zip`), pre-cache, train and save the result with **⬇ Download LoRA**.
5. **When you finish, Stop and then Terminate the pod.** Closing the browser does not stop billing, and a stopped pod still pays for its volume.

The image ([`ghcr.io/academiasd/loralab-trainerstudio`](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pkgs/container/loralab-trainerstudio)) only holds the environment; the code comes from this repository on every start, so the pod always runs the latest version. `LORALAB_REF` pins a branch or tag. The image is built from `docker/` by GitHub Actions. The deploy link includes the AcademiaSD referral code, which gives the channel RunPod credit at no cost to you.

## 🌐 Remote access

The launcher and the trainers are web pages, so you can train from a laptop, a tablet or a phone while the GPU works on another PC. By default they only answer this PC (`127.0.0.1`).

1. On the training PC, click **🌐 Remote access** at the bottom of the launcher.
2. Tick **Allow other devices on the network**, set a **user and password** and, if you need them, other ports (4990 for the launcher, 5000 for the trainers).
3. Restart the launcher. The panel shows the address to open from the other device, e.g. `http://192.168.1.20:4990`.

- The training PC never asks for the password; other devices always do. Without a password, network access is refused.
- **Behind a reverse proxy** that already asks for a login (Authelia, Authentik, Cloudflare Access...), tick **I use my own authentication** to drop the built-in login, and set **Trainer public URL** (e.g. `https://trainer.example.com`) so the launcher links there instead of `host:5000`. Without a proxy with authentication in front, that option leaves the PC open to anyone on the network.
- On Windows, allow Python through the firewall the first time it asks (private networks).
- **Browse** buttons open a dialog on the training PC's screen, so from another device the folder ones switch to the web folder browser, and for files you type the path.
- **⬆ Upload** in the Dataset Manager (or dragging files onto it) sends images, captions or a whole `.zip` from your device to the dataset folder, and **⬇ Download LoRA** under *Send to Models* saves the trained LoRA on your device.
- The settings can only be changed from the training PC and are saved in `settings/network.json` (the password as a hash).
- It is plain HTTP, meant for your home network. **Do not open these ports to the Internet**: to connect from outside, use [Tailscale](https://tailscale.com) or an SSH tunnel (`ssh -L 4990:localhost:4990 -L 5000:localhost:5000 user@training-pc`).

## 🐍 Using your own Python environment

The installers create `venv\` and install everything there. To use your own environment instead (conda, uv...), install `requirements.txt` in it and set **`LORALAB_PYTHON`** to its python before starting; every launcher uses it instead of `venv\`:

```bat
set LORALAB_PYTHON=C:\Users\you\miniconda3\envs\loralab\python.exe
Start_LoRAlab-TrainerStudio.bat
```

```bash
LORALAB_PYTHON=~/miniconda3/envs/loralab/bin/python ./Start_LoRAlab-TrainerStudio.sh
```

It needs Python 3.13, the CUDA 13.0 build of PyTorch (`requirements.txt` takes it from the PyTorch index), diffusers from its main branch and, for MiniMax-H3 clips, ffmpeg on the PATH.

## 📚 Technical notes

Detailed measurements and the reasoning behind each design decision are in `docs\`: [Qwen-Image 2.1](docs/README_QwenImage21.md) · [Krea 2](docs/README_Krea2.md) · [LTX-2.3](docs/README_LTX23.md) · [LTX 2.5](docs/README_LTX25.md) · [MiniMax-H3](docs/README_MiniMaxH3.md) · [Wan 2.2](docs/README_Wan22.md) (VRAM tables, block swap, video and audio datasets, RefMods and every setting) · [Linux](docs/Linux.md).

## 🛠️ Tools for advanced users

`tools\` contains the scripts used to build the NF4 models from the originals (`Run_Conversor_Krea2.bat`, `Run_Conversor_LTX23.bat`, `5_conversor_QwenImage21_NF4.py`, `5_conversor_ZImage_NF4.py`, `5_conversor_Flux1_NF4.py`, `5_conversor_Klein9B_NF4.py`, `5_conversor_Fibo2_NF4.py`) and a `.parquet` dataset extractor for Qwen-Image 2.1 (`6_extract_parquet.py`). They are not needed to train: the trainers download the ready-made NF4 models.

**Before merging changes to the interfaces or servers**, `tools/smoke_test_ui.py` checks every trainer in under a minute: it starts each server and, in a headless Chrome or Edge, does what the **Pre-Cache**, **Start / Resume** and **Save JSON** (while training) buttons do, without launching anything. It fails on a button that never reaches its script, a JavaScript error or a save that does not answer `ok`, and it works on a temporary copy, so your settings are not touched. No extra packages: it needs Chrome, Edge or Chromium installed.

```bash
venv\Scripts\python tools\smoke_test_ui.py                # all trainers, current files (Linux: venv/bin/python tools/smoke_test_ui.py)
venv\Scripts\python tools\smoke_test_ui.py --only sdxl    # one or more trainers, comma-separated
```

## 📁 Structure

```text
AcademiaSD_LoRAlab-TrainerStudio/
├── Start_LoRAlab-TrainerStudio.bat   # Launcher (.sh on Linux)
├── Update_LoRAlab-TrainerStudio.bat  # Updater (.sh on Linux)
├── Install_LoRAlab-TrainerStudio.bat, Install_Triton_SageAtten220.bat (and their .sh)
├── Install_LoRAlab-TrainerStudio_AMD.bat / .sh   # AMD installer (experimental)
├── requirements.txt                  # Dependencies, for your own environment (LORALAB_PYTHON)
├── code/                             # Run_LoRAlab-<Model>.bat / .sh
├── scripts/                          # launcher.py, server_<model>.py, 0_caption / 1_pre_cache / 2_train_lora, remote_access.py, file_transfer.py, i18n.py, lora_options.py, refmod.py, melband/
├── GUI/                              # launcher.html, launcher.json, trainer_ui_<model>.html, i18n.js
│   └── locales/                      # Translations: <language>.json (English is the built-in text)
├── docs/                             # Technical notes per trainer
├── assets/                           # Covers and logos
├── tools/<model>/                    # NF4 converters and dataset tools (tools/all-smi/ on AMD Windows)
├── Example_Dataset/                  # Small example dataset (MiniMax-H3)
├── Models/                           # Downloaded and converted models
├── Outputs/                          # LoRA checkpoints, previews and final LoRAs
├── Cache_Data/                       # Text embeddings and VAE latents
└── settings/                         # Your settings, HF token, network.json and ui.json (created on first use, never uploaded)
```

Models (`Krea-2-NF4`, `LTX23-NF4`, `LTX25-NF4`, `MiniMax-H3-NF4`, `Qwen-Image21-NF4`, `Z-Image_NF4`, `Anima-Base`, `Anima-2.9B`, `FLUX.1-Dev_NF4`, `FLUX.2-Klein-9B_NF4`, `FLUX.3-Image-Klein_NF4`, `Ideogram4-NF4`, `Ideogram46-NF4`, `MOSS-Image-NF4`, `Ming-Image_NF4`, `Fibo2_Dev-NF4`, `Wan22-T2V-A14B-NF4`, `SDXL-Models`, captioners) are created inside `Models/` on first use, and the caches and the LoRA outputs inside `Cache_Data/` and `Outputs/`. Legacy folders in the project root are moved into these folders automatically. A collision keeps both folders and prints a warning, so nothing is overwritten.

---

## 📜 Licenses

The code is released under the **MIT License**. The models keep their own licenses, which also apply to the NF4 versions and to the LoRAs you train — check them before using or sharing results. **Fibo 2.0 is CC BY-NC 4.0: non-commercial use only** (commercial use needs an agreement with BRIA):

| Model | License |
| :--- | :--- |
| Qwen-Image 2.1 (and the Viggle Turbo LoRA) | Qwen Research License — non-commercial |
| Qwen-Image-2512, Qwen-Image-Edit-2511 (and lightx2v's Lightning LoRAs) | Apache 2.0 |
| Krea 2 | Krea 2 Community License |
| LTX-2.3 | LTX-2 Open-Source License |
| LTX-2.5 | LTX-2.x Community License Agreement (free under USD 10 M of annual revenue; LoRAs are derivatives under the same license) |
| MiniMax-H3 | MiniMax-H3 Community License Agreement |
| MiniMax-H3-Image | MiniMax-H3-Image Community License Agreement |
| Wan 2.2 T2V-A14B | Apache 2.0 |
| Z-Image (and the Z-Image-Fun-Lora-Distill preview LoRA) | Apache 2.0 |
| Anima and Anima 2.9B | CircleStone Labs Non-Commercial License (plus the NVIDIA Open Model License for Cosmos). Images you generate can be used commercially |
| FLUX.1 [dev] | FLUX.1 [dev] Non-Commercial License — non-commercial |
| FLUX.2 Klein 9B (and the Klein 9B turbo preview LoRA) | FLUX Non-Commercial License — non-commercial |
| FLUX.3 Image Klein (and NoiseToNova's PDD turbo LoRA) | FLUX Kommunity License (see the model card) |
| MOSS-Image Base and SFT (and darask0's 4-step turbo adapter) | Apache 2.0 |
| MOSS-Image-Edit-HQ armV5 / armV4 LoRAs (akhaliq, downloaded at run time) | Apache-2.0 |
| Moss-Image-Edit LoRA (chinoll, downloaded at run time) | GPL-3.0 (the project's license; no separate license is given for the weights) |
| Boogu-Image-0.1-Edit | Apache 2.0 |
| Ideogram 4 | Ideogram Non-Commercial Model Agreement — non-commercial; LoRAs are model derivatives under the same license |
| Ideogram 4.6 | Ideogram 4.6 Non-Commercial License — non-commercial; LoRAs are model derivatives under the same license |
| SDXL Base 1.0, RealVisXL V5.0 | CreativeML Open RAIL++-M |
| Pony Diffusion V6 XL, Illustrious XL v0.1, NoobAI-XL 1.1 | Fair AI Public License 1.0-SD |
| Juggernaut XI v11 | CC BY-NC-ND 4.0 — non-commercial |
| Qwen3-VL-4B (MiniMax-H3 captioner) | Apache 2.0 |
| InsightFace buffalo_l (optional face likeness, downloaded only after accepting its terms) | Non-commercial research purposes only |

Built with PyTorch, Diffusers, Transformers, PEFT, bitsandbytes, Flask and the Hugging Face Hub.

## 🙏 Contributors

- **[Jonathan Hecl (@jonathanhecl)](https://github.com/jonathanhecl)** — Linux support ([PR #1](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/1)). Thank you!
- **[Synergyart (@Synergyart)](https://github.com/Synergyart)** — Training that keeps running after closing the tab, per-file dataset uploads and non-blocking notifications ([PR #10](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/10)), the Krea 2 preview fix ([PR #11](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/pull/11)), and detailed bug reports such as the missing C compiler in the RunPod image ([#15](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/15)). Thank you!
- **[Cappyadams (@Cappyadams)](https://github.com/Cappyadams)** — AMD support: the [guide for AMD GPUs on Windows](https://civitai.com/articles/36293/training-krea-2minimax-h3etc-lora-on-low-vram-low-ram-amd-gpu-windows) the AMD installer is based on, and the first confirmed AMD training on an RX 7800 XT ([#8](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/issues/8)). Thank you!

## 🧩 Third-party code and credits

Code adapted or copied from other projects, and the work it builds on:

| Project | Used for | License |
| :--- | :--- | :--- |
| [Fizgig](https://github.com/shootthesound/Fizgig) by [@shootthesound](https://github.com/shootthesound) | MiniMax H3 sigma sampling (`sample_sigmas`) and the video VAE encoder (`MiniMaxH3VideoVAEEncoder`), adapted | Apache-2.0 |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Origin of the MiniMax H3 video VAE that Fizgig ported; native layer names and LoRA layouts the exports follow | GPL-3.0 |
| [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) by ModelScope | Boogu Image Edit model, pipeline and training module; `scripts/boogu_diffsynth_train.py` is adapted from its `examples/boogu_image/model_training/train.py` | Apache-2.0 |
| [Diffusers](https://github.com/huggingface/diffusers) | Model classes and pipelines; MiniMax H3 audio positions copied from `build_packed_sequence`; Qwen-Image prompt templates, latent packing and edit sizes from `QwenImagePipeline` / `QwenImageEditPlusPipeline`, followed in `scripts/qwen_image2512_model.py` | Apache-2.0 |
| [Mel-Band-Roformer-Vocal-Model](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model) by KimberleyJensen | `scripts/melband/mel_band_roformer.py`, vendored with its source header (vocal separation for MiniMax H3 audio datasets) | not stated |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) by lucidrains | Architecture the Mel-Band RoFormer code derives from | MIT |
| [librosa](https://github.com/librosa/librosa) | Mel filter bank reimplemented in `scripts/melband/mel_converter.py` | ISC |
| [ai-toolkit](https://github.com/ostris/ai-toolkit) by ostris | Reference for the MiniMax H3 LoRA key layout and the caption text-encoder allowlist | MIT |
| [all-smi](https://github.com/lablup/all-smi) by Lablup | AMD GPU VRAM for the trainers' panel on Windows (`scripts/gpu_stats.py` reads its JSON snapshot; the AMD installer downloads the signed binary) | Apache-2.0 |
| [ADLX](https://github.com/GPUOpen-LibrariesAndSDKs/ADLX) by AMD | AMD GPU VRAM and temperature on Windows (`scripts/gpu_stats.py`, through the `amd-adlx` package the AMD installer installs) | ADLX SDK License |
| [LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS) by KohakuBlueleaf | The LoKr method in `scripts/lora_options.py`: Kronecker factorization, initialization and `lokr_*` key layout (reimplemented for NF4 layers) | Apache-2.0 |
| [rsLoRA](https://arxiv.org/abs/2312.03732) (Kalajdzievski) and [LoRA+](https://arxiv.org/abs/2402.12354) (Hayou, Ghosh, Yu) | The `alpha/√rank` scaling and the separate learning rate for `lora_B` | papers |
| [DoRA](https://arxiv.org/abs/2402.09353) (Liu et al.) | The magnitude / direction decomposition, trained through PEFT's `use_dora` | paper |
| [Diffusers FLUX.1 LoRA trainer](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux.py) | FLUX.1 training recipe: velocity target and guidance input, followed in `scripts/2_train_lora_flux1.py` | Apache-2.0 |
| [Diffusers FLUX.3 Klein LoRA trainer](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux3_klein.py) | FLUX.3 Klein training recipe: timestep shift, position ids, text window and LoRA targets, followed in `scripts/2_train_lora_flux3klein.py` | Apache-2.0 |
| [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) by the OpenMOSS Team | The MOSS-Image transformer of `pipeline_moss_image.py`, adapted in `scripts/moss_image_model.py` (NF4 layers, gradient checkpointing); prompt encoding, preview guidance, training noise schedule (technical report) and caption guide | Apache-2.0 |
| [kohya-ss sd-scripts](https://github.com/kohya-ss/sd-scripts) | `ss_*` LoRA metadata convention, SDXL LoRA key format and 75-token caption chunking | Apache-2.0 |
| [InsightFace](https://github.com/deepinsight/insightface) by deepinsight | SCRFD output decoding and ArcFace 5-point face alignment, reimplemented with NumPy and Pillow in `scripts/face_match.py`; its `buffalo_l` models are downloaded on request (non-commercial research only) | MIT (code) |

Models and LoRAs downloaded at run time (not part of this repository): MelBandRoFormer weights by [Kijai](https://huggingface.co/Kijai/MelBandRoFormer_comfy), the Klein 9B turbo preview LoRA by [kalle07](https://huggingface.co/kalle07/FLUX.2-klein-9B-turbo-lora-set), the FLUX.3 Klein PDD turbo LoRA by [NoiseToNova](https://huggingface.co/NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps), the Qwen-Image 2.1 turbo LoRA by [Viggle](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo), the Qwen-Image-2512 and Edit-2511 Lightning LoRAs by [lightx2v](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning), the MOSS-Image 4-step adapter by [darask0](https://huggingface.co/darask0/MOSS-Image_4-step_adapter_lora) (built on the 8-step adapter by [lodestones](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)), the MOSS-Image-Edit-HQ armV5 and armV4 LoRAs by [akhaliq](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ), the Moss-Image-Edit LoRA by [chinoll](https://huggingface.co/chinoll/Moss-Image-Edit) (whose reference format, from [ComfyUI-Moss-Image-Edit](https://github.com/Chenkin-x/ComfyUI-Moss-Image-Edit), the trainer reimplements), Z-Image-Fun-Lora-Distill by [Alibaba PAI](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill), and the ungated Ideogram 4 NF4 mirror by [Unsloth](https://huggingface.co/unsloth/ideogram-4-nf4-diffusers). Thanks to all of them.

## 💬 Community & Support

- ▶ **YouTube**: [youtube.com/@Academia_SD](https://www.youtube.com/@Academia_SD)
- 𝕏 **X (Twitter)**: [twitter.com/Academia_S_D](https://twitter.com/Academia_S_D)
- 💬 **Discord**: [discord.gg/Syuaduy678](https://discord.gg/Syuaduy678)
- ☕ **Ko-Fi**: [ko-fi.com/academiasd](https://ko-fi.com/academiasd)

Developed with ❤️ by **AcademiaSD**.
