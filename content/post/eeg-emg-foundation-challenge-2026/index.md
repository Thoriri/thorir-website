---
title: "Co-organizing the EEG/EMG Foundation Challenge 2026"
subtitle: A sealed test of whether brain and muscle decoders generalize, held with the Brain and Body workshop at NeurIPS 2026

# Summary for listings and search engines
summary: This autumn I was one of the organizers of the EEG/EMG Foundation Challenge 2026, on the BCI decoding track. Four tracks, sealed test cohorts and a reproducibility audit asked one question, whether a decoder still works on new people and new days, and results were announced at the Foundation Models for the Brain and Body workshop at NeurIPS 2026.

# Link this post with a project
projects: []

# Date published
date: "2026-12-15T07:00:00Z"

# Date updated
lastmod: "2026-12-15T07:00:00Z"

# Is this an unpublished draft?
draft: false

# Show this page in the Featured widget?
featured: false

authors:
- admin

tags:
- Foundation Models
- EEG
- Brain-Computer Interfaces
- Competition
- NeurIPS

categories:
---

This autumn I was part of the organizing team of the [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/), a machine learning competition run with the [Foundation Models for the Brain and Body](https://brainbodyfm-workshop.github.io) workshop at NeurIPS 2026 in Sydney. I worked on Track 02, BCI decoding, with colleagues from Inria Bordeaux and elsewhere. The results and winners' talks were presented at the workshop on 12 December.

## The question

Every paper on biosignal foundation models, mine included, reports numbers on test sets the authors chose and could look at. A challenge removes that freedom. Participants submit code, the code runs on recordings nobody outside the organizing team has seen, and only then does a score come back.

The 2026 edition asked the same question in four domains: does your model still work when the person, the day or the device placement changes?

| Track | Task | Held out |
|---|---|---|
| 01 · EEG-to-Image | Identify which image a person was viewing | New viewers, new images |
| 02 · BCI decoding | Recognize one of three mental commands | Later sessions, new users |
| 03 · Sleep onset | Predict time to sleep from an at-home EEG headband | New nights, new sleepers |
| 04 · EMG-to-Pose | Track hand joint angles from a wrist EMG band | New wearers, new movements |

Pretraining was open: teams could use any public dataset before fine-tuning on the track data. Each sealed submission ran on a single GPU with a time limit.

## Track 02: can you recognize a BCI command on a different day?

The track I helped organize uses the PROTEUS dataset from Inria Bordeaux. Participants in those recordings perform one of three cued mental tasks: kinesthetic motor imagery, mental subtraction, or word generation. The public training data contain early sessions from ten people, recorded with 41 EEG channels.

The sealed evaluation is where it gets hard. It combines *later* sessions from those same people with recordings from people who are not in the training data at all. Anyone who has run a BCI experiment knows that a classifier calibrated on Monday tends to disappoint on Thursday, and this track measures exactly that drift, together with the jump to a new user. The score is balanced accuracy, averaged so that no single participant or session dominates. Chance is 33.3%.

My part was the general organization of the track, and at the end the reproducibility audit of the top entries, which I did together with Arnault Caillet: rerunning the leading submissions to confirm that the scores on the leaderboard are the scores the code actually produces.

## How it went

By the time sealed submissions closed on 21 November, the [challenge site](https://neural-interfaces26.github.io/) counted 1,197 teams and 8,622 submissions across the four tracks.

On Track 02, the top of the sealed leaderboard sits at about 87% balanced accuracy, with the leading entries within a point of each other. That is far above chance on sessions and people the models never saw, which I find encouraging for cross-session BCI. The official standings and the winners' own descriptions of their methods are being published by the challenge team, and I will link them here once they are out rather than paraphrase them.

One observation from the organizers' side is worth stating already. Most of the best submissions contained ensemble code, so in a challenge with "foundation" in its name, careful combinations of tuned models did very well this year. Whether a single pretrained model can beat a tuned ensemble under the same compute limit is, to me, the open question the sealed results now make concrete.

## Thanks

Thanks to Simon Kojima, who led Track 02, to the Inria Bordeaux team for the dataset, to the core team who built and ran the infrastructure, and to everyone who submitted. I could not be in Sydney for the ceremony, and I am grateful to the colleagues who presented the results there.

## Further reading

* 🏁 [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/), with the [tracks and data](https://neural-interfaces26.github.io/tracks.html) and the [leaderboard](https://neural-interfaces26.github.io/leaderboard.html)
* 👥 [Organizers](https://neural-interfaces26.github.io/organizers.html)
* 🧠 [Foundation Models for the Brain and Body, NeurIPS 2026 workshop](https://brainbodyfm-workshop.github.io)
* 💻 Our own models in this space: the [BioFoundation project](/project/biofoundation/)
