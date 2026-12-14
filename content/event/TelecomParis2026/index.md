---
title: "Télécom Paris – Biosignal Foundation Models for Wearable Devices"
slug: telecom-paris-biosignal-foundation-models-for-wearable-devices

event: "From Foundation Models to Physical Intelligence: Embodied, Wearable, and Edge AI"
event_url: "https://www.telecom-paris.fr/agenda/from-foundation-models-to-physical-intelligence"
tags:
  - Invited Talk
  - Foundation Models
  - Biosignals
  - Edge Deployment
  - Quantization
  - TinyML
location: Télécom Paris, Institut Polytechnique de Paris, Palaiseau, France
address:
  street: 19 place Marguerite Perey
  city: Palaiseau
  region: Île-de-France
  postcode: '91120'
  country: France

summary: Invited research talk on biosignal foundation models for wearables, followed by a technical session on quantization and deployment on ultra-low-power hardware, at the Télécom Paris workshop "From Foundation Models to Physical Intelligence".
abstract: |
  Invited contribution to the Télécom Paris workshop *From Foundation Models to Physical Intelligence: Embodied, Wearable, and Edge AI*, in two sessions. The research talk, **Biosignal foundation models for wearable devices: from EEG and EMG to multimodal models at the edge**, followed five questions from the signal to the chip: reading any electrode layout (CEReBrO, LUNA), scaling linearly with recording length (FEMBA, LuMamba), choosing the pretraining objective (reconstruction against LeJEPA), transferring beyond EEG (TinyMyo, PanLUNA), and running on the wearable itself, where all of our encoders execute on the GAP9 microcontroller in 89 ms to 1.7 s per window. The technical session, **Deploying biosignal foundation models on ultra-low-power edge hardware**, walked one model from 32-bit float to verified integer code on the chip: post-training and quantization-aware quantization, tiling and staged weight loading, lifetime-based memory planning, and layer-by-layer verification against a bit-exact reference.

date: "2026-11-24T09:00:00+01:00"
all_day: true

publishDate: "2026-11-25T00:00:00Z"

authors: []

featured: true

image:
  caption: "Title slide of the research talk at Télécom Paris"
  focal_point: Center
  filename: featured.png
  preview_only: false

links:
  - icon: file-powerpoint
    icon_pack: fas
    name: Technical session slides
    url: "uploads/telecom_paris_2026_workshop_slides.pdf"
  - icon: pen-nib
    icon_pack: fas
    name: Write-up
    url: "/post/telecom-paris-foundation-models-workshop-2026/"
  - icon: external-link-alt
    icon_pack: fas
    name: Workshop page
    url: "https://www.telecom-paris.fr/agenda/from-foundation-models-to-physical-intelligence"
url_code: "https://github.com/pulp-bio/biofoundation"
url_pdf: ""
url_slides: "uploads/telecom_paris_2026_talk_slides.pdf"
url_video: ""

slides: ""

projects: []
---

Two invited sessions at a one-day workshop on foundation models for physical systems, hosted by Télécom Paris. The full account, with figures from both decks, is in the [write-up](/post/telecom-paris-foundation-models-workshop-2026/).

## Sessions

- **Research talk:** *Biosignal foundation models for wearable devices: from EEG and EMG to multimodal models at the edge.* How CEReBrO, LUNA, FEMBA, LuMamba, TinyMyo and PanLUNA each answer one constraint the wearable imposes, and what they cost on GAP9.
- **Technical session:** *Deploying biosignal foundation models on ultra-low-power edge hardware.* One model, TinyMyo, followed from float to integer code on the chip: quantization, tiling, memory planning and verification.

## Slides & resources

- [Download the research talk slides (PDF) →](/uploads/telecom_paris_2026_talk_slides.pdf)
- [Download the technical session slides (PDF) →](/uploads/telecom_paris_2026_workshop_slides.pdf)
- [Read the write-up →](/post/telecom-paris-foundation-models-workshop-2026/)
- [BioFoundation codebase →](https://github.com/pulp-bio/biofoundation)

## Related work

- [LUNA publication →](/publication/2025-neurips-luna/)
- [BioFoundation project →](/project/biofoundation/)
