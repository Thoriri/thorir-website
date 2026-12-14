---
title: "Invited Talk and Technical Session at Télécom Paris"
subtitle: Biosignal foundation models for wearable devices, and what it takes to run them on a milliwatt chip

# Summary for listings and search engines
summary: On 24 November 2026 I gave an invited research talk and a technical session at the Télécom Paris workshop "From Foundation Models to Physical Intelligence". The talk followed five questions from the signal to the chip; the session walked one model from 32-bit float to integer code on GAP9. Slides for both are linked.

# Link this post with a project
projects:
  - biofoundation

# Date published
date: "2026-11-24T17:00:00+01:00"

# Date updated
lastmod: "2026-12-14T09:00:00Z"

# Is this an unpublished draft?
draft: false

# Show this page in the Featured widget?
featured: false

# Featured image
# Place an image named `featured.jpg/png` in this page's folder and customize its options here.
image:
  caption: 'Title slide of the research talk, Télécom Paris, 24 November 2026'
  focal_point: "Center"
  placement: 2
  preview_only: false

authors:
- admin

tags:
- Invited Talk
- Foundation Models
- Biosignals
- Edge Deployment
- Quantization

categories:
---

On 24 November I was at Télécom Paris, part of Institut Polytechnique de Paris, for the workshop [From Foundation Models to Physical Intelligence: Embodied, Wearable, and Edge AI](https://www.telecom-paris.fr/agenda/from-foundation-models-to-physical-intelligence). The day covered foundation models for robotics and for biosignals, and the embedded side of both: compression, quantization and hardware-aware optimization. I was invited to contribute two afternoon sessions: a research talk on our biosignal foundation models, and a technical session on getting them onto an ultra-low-power chip.

This post is a short record of both, with the slides.

* 📑 [Research talk slides (PDF, 40 slides, 3 MB)](/uploads/telecom_paris_2026_talk_slides.pdf)
* 📑 [Technical session slides (PDF, 104 pages, 16 MB)](/uploads/telecom_paris_2026_workshop_slides.pdf)

## The talk: five questions from the signal to the chip

The talk was titled *Biosignal foundation models for wearable devices: from EEG and EMG to multimodal models at the edge*. Our lab is in the unusual position of building the processor, the wearable and the model, so I organized the talk around the five questions a wearable asks of any model, and the work that answered each one.

![Slide: five questions take us from the signal to the chip. Any layout, hours of signal, objective, other signals, on the chip.](talk-five-questions.png "The outline of the talk: five questions from the signal to the chip")

**Which electrodes are available?** Every EEG dataset wires its electrodes differently, and a pair of glasses has four where a research cap has 64. [CEReBrO](/publication/2025-arxiv-cerebro/) first made attention cheaper by alternating along time and across channels. [LUNA](/post/luna_eeg_foundation_model/) then removed the fixed layout altogether: one set of learned queries reads whatever channels are present into a latent of fixed shape.

**How much history can we use?** Full attention grows with the square of the window, and recordings last hours. [FEMBA](/publication/2025-embc-femba/) replaces pairwise attention with one forward and one backward scan, so cost grows linearly with time. FEMBA-Tiny needs up to 27× fewer operations per forward pass than EEGFormer-Large, and on abnormal EEG it comes within 0.63 points of a model 47 times its size. [LuMamba](/post/lejepa_eeg_pretraining/) is the natural combination: LUNA's queries for the layout, FEMBA's scan for time, in 4.6M parameters.

**What should the encoder predict?** With LuMamba we compared rebuilding the masked waveform against predicting an embedding with LeJEPA. Combining both reaches 0.97 AUPR on Alzheimer's detection, on an electrode layout absent from pretraining. It is not a free win: on artifact and slowing detection, reconstruction alone still leads, and the right objective depends on the task.

**Does it transfer beyond EEG?** [TinyMyo](/publication/2025-arxiv-tinymyo/) applies the same recipe to muscle signals, with one 3.6M-parameter encoder shared across hand gestures, wristband gestures, finger angles and silent speech. [PanLUNA](/publication/2026-aicas-panluna/) pretrains on EEG, ECG and PPG together: a single 5.4M-parameter encoder lands 0.4 points behind a 311M-parameter EEG specialist on abnormal EEG, and also handles sleep staging and ECG diagnosis.

**Will it fit and run on the wearable?** Even these compact models exceed the 1.5 MB of on-chip memory of GAP9 once quantized to 8 bits, so weights are fetched block by block while the chip computes. With that in place, all of our encoders run on GAP9, from 89 ms to 1.7 s per window.

![Slide: latency and energy per window on GAP9 for FEMBA, TinyMyo, TinyissimoMyo, PanLUNA, LUNA and CEReBrO.](talk-gap9-latency.png "Measured latency and energy per input window on GAP9")

One row in that table is worth a second look. FEMBA has the fewest operations and the longest latency, because the state-space recurrence serializes on a parallel core. Operation counts do not tell you what a chip will do, which is why we design the model and its hardware mapping together.

I closed with where this goes next: richer signals such as wearable ultrasound, and recursive models that trade memory for compute, which suits chips where compute headroom is growing much faster than memory.

## The technical session: one model, from float to the chip

The second session, *Deploying biosignal foundation models on ultra-low-power edge hardware*, took the last question of the talk and opened it up. Rather than survey techniques, I followed a single model, TinyMyo, the whole way down.

![Slide: a signal trace drawn in 32-bit float, in 8 bits with 255 levels, and in 4 bits with 15 levels.](workshop-title.png "Opening slide of the technical session")

The starting point is a mismatch. One layer of the model holds 147,456 weights, which is 576 KiB in 32-bit float. The working memory next to the processor holds 128 KiB. Everything in the session follows from closing that gap without changing the answer.

**Quantization.** With fewer bits you have to choose between coarse steps and clipped peaks. For TinyMyo on a six-gesture task (86.9% balanced accuracy in float), 8-bit weights and activations cost nothing, and neither do 4-bit weights with 8-bit activations. Going to 4-bit activations loses three points; quantization-aware training wins back 1.4 of them, and only if you stop after the first epoch. So the 4-bit-weight, 8-bit-activation model is the one worth taking to hardware. The same experiment separates architectures: without retraining, 4-bit weights cost LUNA nothing and cost FEMBA about 12 points on abnormal EEG.

**Memory.** Even as 8-bit integers a layer does not fit in the working memory, so it is computed in tiles. Weights stay in external memory and are staged in layer by layer, with two buffers so that loading, computing and finishing overlap. Activation buffers are placed by lifetime: a buffer's memory is free again after its last reader, which lets sixteen buffers share seven slots.

**Execution and verification.** The accelerator takes the matrix products and the cores do everything else. One point the session makes explicit: the predicted class can match the reference while individual numbers are wrong, so we compare every element of every integer layer against a bit-exact reference. In our November test build of TinyMyo on the GAP9 board, all 88 integer layers match and one inference takes about 380 ms and 30 mJ. That is a measurement of the build, not yet of accuracy on a full dataset on the device, which is the next step.

![Slide: the deployment flow in eight steps, four in a notebook and four on the chip.](workshop-flow.png "The flow of the session: four steps in a notebook, four on the chip")

The session was built so that the first half of this flow can be rerun at home in a notebook, and the on-chip half was shown as worked examples. The deck also includes two short recorded examples from our group of what the same chip does inside a device: EEG glasses that classify eye movements, and an EEG headband used to steer a drone.

## Thanks

Many thanks to Duc-Han Le and the Télécom Paris team for the invitation, and for putting robotics, biosignals and embedded AI in the same room for a day.

## Further reading

* 📅 [Official workshop announcement, Télécom Paris](https://www.telecom-paris.fr/agenda/from-foundation-models-to-physical-intelligence)
* 🎤 [Talk entry with abstract and slides](/talk/telecom-paris-biosignal-foundation-models-for-wearable-devices/)
* 💻 [BioFoundation code and pretrained models](https://github.com/pulp-bio/BioFoundation), and the [BioFoundation project page](/project/biofoundation/)
* 📝 Deep dives on [LUNA](/post/luna_eeg_foundation_model/) and [LuMamba and LeJEPA](/post/lejepa_eeg_pretraining/)
