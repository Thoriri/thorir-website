---
title: "On the Jury of the Forgis × NVIDIA Physical AI Hackathon"
subtitle: A weekend of machine learning on real industrial robot cells, seen from the judging side

# Summary for listings and search engines
summary: On 13 December 2026 I served as an invited jury member at the Forgis × NVIDIA Physical AI Hackathon at DARE Campus in Schlieren, alongside jurors from NVIDIA, Google DeepMind and BFH, judging live demonstrations on real industrial robot cells.

# Link this post with a project
projects: []

# Date published
date: "2026-12-14T09:00:00Z"

# Date updated
lastmod: "2026-12-14T09:00:00Z"

# Is this an unpublished draft?
draft: false

# Show this page in the Featured widget?
featured: false

# Featured image
# Place an image named `featured.jpg/png` in this page's folder and customize its options here.
image:
  caption: 'The jury introduction at the Forgis × NVIDIA Physical AI Hackathon, DARE Campus, Schlieren'
  focal_point: "Center"
  placement: 2
  preview_only: false

authors:
- admin

tags:
- Physical AI
- Robotics
- Hackathon
- Jury

categories:
---

On Sunday 13 December I served as an invited jury member at the [Forgis × NVIDIA Physical AI Hackathon](https://luma.com/oj617tvc), held at DARE Campus in Schlieren, just outside Zürich. Six months ago I was at the same venue [giving a lightning talk](/talk/forgis-research-night-learning-to-dream-in-eeg/) at a Forgis Research Night, so it was good to come back in a different role.

## The event

The hackathon ran from 11 to 13 December. It was run by [Forgis](https://www.forgis.com/) through The Forge, its community of Physical AI builders, and supported by NVIDIA through NVIDIA Inception and Silicon Highway. What set it apart from most hackathons is in the name: teams did not work in simulation or on toy setups, but on real industrial robot cells for the whole weekend. The tasks were industrial manipulation problems such as cable insertion, assembly and inspection, each with a dataset collected on the cell, and there was a 10K prize pool.

The weekend ended on Sunday evening with live demonstrations on the cells in front of the jury.

The organizers also have a plan for what the weekend leaves behind. Every run on the cells was recorded with sensor and force/torque ground truth, and they intend to release the runs as an open dataset and benchmark for contact-rich industrial manipulation, together with a paper. That is their announced plan rather than a finished release.

## The jury

I joined four other jurors from industrial and academic robotics:

- **Viviane Marty**, Robotics Developer Relations Manager, NVIDIA
- **Lionel Gulich**, Robotics Engineering Manager, NVIDIA
- **Michael Neunert**, Robotics Research Engineer, Google DeepMind
- **Raphael Rätz**, Professor, Bern University of Applied Sciences (BFH)

![Two organizers on stage at DARE Campus in front of the slide introducing the five jury members.](jury-introduction-stage.jpeg "The organizers introducing the jury at DARE Campus")

## Why a biosignals person cares about robot cells

I am not a roboticist. Most of my research is about making machine learning work under the constraints of physical devices: [foundation models for biosignals](/project/biofoundation/), and inference on processors with a milliwatt budget. But the problem these teams faced is one I recognize. It is not enough for a model to do well on a benchmark. It has to keep working when it meets real sensors, real hardware and real timing constraints, and a live demo is an honest test of that because nothing can be rerun or cherry-picked.

That is also the reason I find Physical AI an interesting direction, and why I was glad to look at it through the eyes of people who build it.

## Thanks

Many thanks to Forgis and NVIDIA for the invitation, to my fellow jury members, and to all the teams for the work they put in over the weekend.

## Further reading

* 📅 [Official event page](https://luma.com/oj617tvc)
* 🤖 [Announcement on Open Robotics Discourse](https://discourse.openrobotics.org/t/forgis-x-nvidia-physical-ai-hackathon-zurich-11-13-dec/60508)
* 🏭 [Forgis](https://www.forgis.com/)
