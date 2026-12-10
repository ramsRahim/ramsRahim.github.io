---
title: "Which One Do You Mean? Asking the Other Camera Didn't Fix Cross-View Object Matching"
short_title: "Asking the other camera didn't help"  # shown on the home page
description: "I tested whether a camera that can't tell which object another camera means should ask it a question, rather than just look again or receive a second picture. On 1,197 Ego-Exo4D queries the case asking was built for almost never came up, and asking talked the receiver into seeing objects that weren't there."
tags: [multi-camera, vlm-agents, ego-exo, negative-results]
---

Two cameras watch the same scene. One of them, the **sender**, means a particular object: *that* bowl, *that* knife. The other, the **receiver**, has to find the same object in its own view. Often it narrows things down to two candidates and can't decide. Two bowls look alike, or the object has just come back out from behind someone's arm.

The tempting fix is a dialogue. The receiver asks "is it the one next to the stove, or the one by the window?", and the sender, which can see the object, answers. Multi-agent systems are full of this kind of exchange. The question is whether it buys anything over simpler things the receiver could do on its own: **look again** more carefully at its own view, or just **receive a second picture** from the sender without asking anything.

That second comparison matters more than it looks. Recent work on agentic tracking ([AgenTAP](https://arxiv.org/abs/2611.34943)) found that a single VLM agent gains a lot simply by being allowed to zoom in and inspect again. So the bar for "asking" isn't a receiver that can't look again. It's a receiver that can.

Before running anything, I fixed the rule. If asking only helps cases that local inspection already fixes, drop the dialogue. If it consistently fixes wrong-object matches after an occlusion that survive both local inspection and a fixed second picture, that's a result worth building on.

<div class="callout" markdown="1">
**TL;DR.** On 1,197 cross-view queries from Ego-Exo4D, the case asking was designed for almost never happened. Only 34 queries (2.8%) were a pick of the wrong one of two leading candidates, 4 of them right after an occlusion, and only **2** survived local inspection and a fixed second picture. Asking fixed both, but that's two queries. Overall, asking made things **worse**: 30.6% accuracy against 35.1% for a single agent with the same tool and byte budget (−4.5 points, 95% CI −6.3 to −2.8). Most of the damage came from the receiver being talked into seeing an object that wasn't in its view. The real bottleneck was earlier in the pipeline: for three in four visible objects, the right one wasn't even among the receiver's two leading candidates.
</div>

## The setup

**Data.** [Ego-Exo4D](https://ego-exo4d-data.org/) films skilled activities (cooking, bike repair, music, sports…) with a head-worn Aria camera and several static exocentric cameras. Its "relations" annotations mark the same object with a mask in two views. I took 300 object tracks from 191 recordings of the validation split, 150 in each direction (Aria → static camera and static camera → Aria), and 4 frames per track. That gives 1,197 queries after dropping 3 with empty annotation masks. In 325 of them the object isn't visible in the receiver's view, so the right answer is "not visible". In 248, the object has just reappeared after being hidden. I used the 448-pixel downscaled videos.

**Receiver pipeline.** No training anywhere. FastSAM proposes object masks in the receiver's frame. SigLIP2 shortlists the 8 most similar to the sender's message. Qwen3-VL-8B looks at the shortlist drawn on the frame and picks one, or says the object isn't visible. A query counts as correct if the pick overlaps the annotated mask with IoU ≥ 0.5, or if the receiver correctly says "not visible".

**Messages.** The sender (the same model in its own context) can send a text caption, a tight crop of the object, a crop with some context, or the whole frame with the object boxed. Each image message is compressed to fit 1, 4 or 16 KB.

## 1. What should the sender send?

Before any dialogue, I checked that the choice of message matters at all. The best single message for each byte budget:

| Budget | Best fixed message | Accuracy | Best message per track (oracle) |
|---|---|---:|---:|
| 1 KB | caption (about 120 bytes) | 33.3% | 42.9% |
| 4 KB | tight crop | 37.3% | 47.2% |
| 16 KB | context crop | 38.0% | 48.6% |

Two things stood out:

- **A one-sentence caption is nearly as good as a 16 KB picture:** 33.3% against 38.0%, at about one hundredth of the bytes.
- **The right message depends on the object.** Choosing the best message per track would gain about 10 points at every budget (95% CI lower bounds above 8). That cleared the bar I'd set for continuing (5 points), so there was room for a smarter exchange to help.

The VLM matters a lot. SigLIP2 on its own, picking the most similar proposal, reached at most 18.4%.

## 2. The resolution study

Every method starts from the same first pass. The sender sends a caption, and the receiver commits to a candidate and a runner-up. Each method then decides between those two and "not visible", with the same budget: at most 4 KB sent between cameras.

| Method | What it does |
|---|---|
| Local inspection | The receiver zooms into both candidates in its own video and looks at its own frames from 1–3 s earlier. Nothing is sent between cameras. |
| Fixed context crop | The sender sends an unrequested crop with context. |
| Fixed whole frame | The sender sends its whole frame with the object boxed. |
| **Ask the other camera** | The receiver asks one question meant to separate its two candidates. The sender answers in at most 25 words and may attach one crop of its choice. |
| Single controller | The control for asking: one agent requests one crop of its choice from the other camera, with the same budget but no sender reasoning. |

The results over all 1,197 queries (first pass: 34.2%):

| Method | Accuracy | Fixed | Broken | Net | Bytes sent | Time per query |
|---|---:|---:|---:|---:|---:|---:|
| Local inspection | 33.6% | 54 | 61 | −7 | 0 | 2.3 s |
| Fixed context crop | 34.5% | 51 | 47 | +4 | 3,750 | 1.6 s |
| Fixed whole frame | 33.7% | 43 | 49 | −6 | 4,020 | 1.6 s |
| **Ask the other camera** | **30.6%** | 49 | **92** | **−43** | 3,505 | 6.0 s |
| Single controller | **35.1%** | 49 | 38 | +11 | 3,693 | 2.5 s |

No method moved accuracy much. Every one of them fixed about 50 answers, and they differed mainly in how many right answers they broke. Asking broke the most, by far, and took more than twice as long.

The one subset where asking came out ahead was queries right after an occlusion: +2.0 points over the single controller (95% CI +0.4 to +4.0, n = 248). That is real but small, and the first pass gets only 10.9% of these right, so there's little to work with.

## 3. The case asking was built for almost never happened

The rule I'd fixed in advance asks about one specific failure: the target is one of the receiver's two leading candidates, the receiver picked the other one, the object has just come back after an occlusion, and neither local inspection nor either fixed second picture corrects it.

Counting down:

| | Queries |
|---|---:|
| All queries | 1,197 |
| Target visible | 872 |
| Target among the two leading candidates | 228 |
| …and the receiver picked the other one (a wrong-identity error) | 34 |
| …right after an occlusion | 4 |
| …still wrong after local inspection and both fixed pictures | **2** |

Asking fixed both of those 2; the single controller fixed neither. But my rule asked for at least 5 such fixes from at least 3 recordings before I'd call it a result, and I didn't get close. It wasn't a clean "drop" either: asking did fix 7 wrong-identity errors that local inspection missed. So the formal verdict is **inconclusive**.

I'm stopping anyway, because more data can't rescue it. The rule had a second condition, that asking must not break more than 2 points more of the right answers than local inspection does. Asking broke 22.5% of the first pass's right answers, against 14.9% for local inspection. That gap doesn't come from a small sample, so more tracks wouldn't close it.

## 4. Asking talked the receiver into seeing things

Where did asking's 92 broken answers come from? **68 of them were queries where the object really wasn't in the receiver's view**, and the first pass had correctly said so. After the exchange, the receiver picked one of its candidates instead.

Across the 325 queries with no visible target, the receiver claimed to see the object:

| After | Times it claimed the object was there (of 325) |
|---|---:|
| First pass | 89 |
| Single controller | 77 |
| Local inspection | 98 |
| **Asking the other camera** | **137** |

The reason shows up in the transcripts. The sender *can* see the object, so it answers confidently, and its answer reads like confirmation that the object exists:

> **Q:** Is the object next to the scissors or the papers?
> **A:** The object is next to the papers, not the scissors.

The receiver then committed to one of its candidates, but the object wasn't in its view at all. A question shaped like "A or B?" invites an answer that picks one. Even a sender that pushed back didn't always help:

> **Q:** Is the object next to a yellow bottle or a yellow box?
> **A:** Neither, it's a red bottle next to a white mug and metal cup.

After that answer, the receiver still committed to a candidate.

When asking did work, it looked like you'd hope:

> **Q:** Is the object you're pointing at the cutting board or the plate?
> **A:** It's the plate, not the cutting board. The plate is round and metallic, holding red pieces.

There just weren't many queries where that kind of exchange was the missing piece.

## 5. Where the errors actually were

Here is how the first pass went wrong:

| First-pass outcome | Queries |
|---|---:|
| Correct: found the object | 173 |
| Correct: said "not visible" | 236 |
| Said "not visible", but the object was there | **331** |
| The right object wasn't in the shortlist of 8 | 169 |
| FastSAM never proposed the right object | 165 |
| Claimed to see an object that wasn't there | 89 |
| **Picked the wrong one of two leading candidates** | **34** |

Telling look-alikes apart is the smallest category in the table. For the receiver, the hard part is *finding the object at all*. Among visible objects, the right one was among the two leading candidates only 26% of the time. So any method that chooses between those two candidates and "not visible" can reach at most 46% accuracy, however clever the exchange.

For reference, I also ran [O-MaMa](https://github.com/Maria-SanVil/O-MaMa) (ICCV 2025), a matcher trained for exactly this task. Its released checkpoint covers static camera → Aria only, so I ran it on that half (600 queries) with the same FastSAM proposals. It reaches a mean IoU of **0.45**. My best zero-shot message reaches **0.21** on the same visible queries, though I count a "not visible" answer as zero, and O-MaMa never gives one. The best FastSAM proposal averages 0.62, so that's the ceiling for both.

## Caveats

- **One receiver model.** Qwen3-VL-8B is a capable but small VLM. A stronger model might ask better questions and resist leading answers better. It would also inspect locally better, though, and that was the bar.
- **One question per query.** I allowed a single question and answer. A multi-turn exchange, or a receiver allowed to answer "neither" more explicitly, might break fewer answers. It wouldn't create more of the wrong-identity cases asking is meant for.
- **One dataset, validation split only.** Ego-Exo4D's activities often have one obvious object of each kind. Scenes full of near-identical objects (a warehouse, a parts bin) could have many more look-alike confusions. Here they were rare.
- **The first pass starts from a caption.** The resolution study's first pass uses a caption of at most 1 KB, which keeps the comparison focused on the second step. A better first message would change which errors reach that step.
- **Annotation-defined occlusion.** "After an occlusion" means the annotations mark the object as not visible in the receiver's view at some frame in the previous 5 seconds, and visible again now. That's a proxy, not a measured occlusion.

## System requirements

| | |
|---|---|
| **Machine** | NVIDIA DGX Spark: GB10 Grace Blackwell, 128 GB unified CPU/GPU memory; SigLIP2 and Qwen3-VL-8B together need about 25 GB |
| **Data** | Ego-Exo4D relations annotations for the validation split (381 MB) and the 448-pixel downscaled videos of 191 recordings (30 GB), via the Lab22 download tool |
| **Models** | FastSAM-x for proposals; SigLIP2 so400m for the shortlist; Qwen3-VL-8B for every agent (each in its own context); O-MaMa's released checkpoint as a reference |
| **Time** | about 7 hours for the message grid (10 messages × 1,197 queries) and about 5.5 hours for the resolution study (5 methods × 1,197 queries); O-MaMa takes a few minutes |

## What I'm taking from this

I'm stopping this line of work. Three things carry over:

1. **Count the failure before building the fix.** The whole dialogue mechanism was aimed at one kind of error, and a simple tally of first-pass outcomes would have shown it was the rarest one. I had that table after phase 1 and went ahead because the headroom gate passed. The gate asked whether the *message* mattered, not whether the *failure I cared about* was common.
2. **A peer that can see the object is a leading witness.** When the sender always sees the object and the receiver often doesn't, the sender's answers lean toward "it's there". A dialogue between them needs a way for "I don't see it" to survive the conversation. In my runs it usually didn't.
3. **In cross-view object matching, finding comes before choosing.** Most errors were a missing proposal, a shortlist that missed the object, or a receiver that gave up on an object that was in its view. Any communication protocol sits on top of those, so that's where the effort should go first.
