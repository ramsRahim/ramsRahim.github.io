---
title: "Did the Camera Change, or the Scene? A Second Camera Didn't Tell Me When to Adapt"
short_title: "A second camera didn't tell me when to adapt"  # shown on the home page
description: "I tested whether a peer camera can tell a test-time adapter when to correct a shift (a camera fault) and when to leave it alone (a real change in the scene). On 516 DexYCB streams it couldn't, because the premise was wrong: knowing exactly when the camera was corrupted didn't help either."
tags: [test-time-adaptation, ood-detection, multi-camera, negative-results]
---

Test-time adaptation has an awkward blind spot. An adapter that keeps re-normalizing a model to whatever its camera currently sees is doing the right thing when the **camera** goes wrong: a colour cast, under-exposure, a lens out of focus, sensor noise. It is doing the wrong thing when the **world** changes: different products on the shelf, a new object on the table. That new content isn't a corruption, and "correcting" toward it only teaches the model a distorted picture of normal.

A single camera can't easily tell those two apart, because both just look like "my inputs moved". A second camera watching the same scene seems like it should help. If my camera's inputs moved and the other camera's didn't, the problem is probably my camera, so correct it. If both moved, the scene probably changed, so leave it alone.

I tested that idea, and it didn't work. The reason it didn't work was more useful than the idea.

<div class="callout" markdown="1">
**TL;DR.** On 516 synchronized two-camera streams from DexYCB, a peer-camera rule for deciding when to adapt scored 85.85%. That is the same as always adapting (85.86%), below never adapting (86.06%), and 0.31 points *worse* than a simple single-camera image-quality rule (95% CI −0.54 to −0.07). The deeper problem is the premise. An oracle that adapts **exactly** when the camera is corrupted scored 85.92%, still below never adapting. In these streams, what decided whether adapting helped was not "camera or scene" but **which objects the stream showed**: adapting cost 2 to 3 points on any camera that kept seeing the same half of the object classes, corrupted or not.
</div>

## The setup

**Data.** [DexYCB](https://dex-ycb.github.io/) (Chao et al., CVPR 2021) films people grasping 21 YCB objects. There are 10 subjects and 100 sequences each, shot by 8 synchronized RealSense cameras on a fixed rig. That rig is exactly what I needed: a real second view of the same scene at the same instant. I cut a 224 px crop around the grasped object in every frame, using the segmentation labels, and kept 15 frames per second.

**Model.** A frozen ViT-B/16 (ImageNet-21k pre-training, ImageNet-1k fine-tuning) with a linear 21-way head trained on subjects 1–4 (24,000 crops). It gets 88.8% on held-out subject 5. Every stream uses subjects 6–10.

**Adapter.** A forward-only test-time adapter I've been working on. It needs no gradients and no stored examples: it keeps running activation statistics as the stream goes by and re-centres eight transformer blocks and the classifier's input feature toward clean reference statistics from the training crops. One practical note is that it had to run in fp32, because its per-sample update rate (2×10⁻⁴) rounds to nothing in bf16.

**Shift detector.** The detector from my [LSF](/research/#lsf) work: a Mahalanobis score on ℓ2-normalized features, here fusing the classifier's input with the last transformer block, which is the layer LSF selected. The camera flags a shift when its score rises 4 standard deviations above its own clean history. I added a second flag on the drift of the mean feature, for a reason I'll come back to.

**Streams.** Each stream pairs camera A, the one that experiences the event, with a peer camera B. Both show 3,000 clean frames, then 4,500 frames after an event, in batches of 64. Each stream shows one half of the 21 products. The "real change" swaps to the other half: different DexYCB sequences, filmed by the same cameras at the same time. I used three ways of splitting the products in half, one designed so that a warm colour cast would look like the change (warm-coloured products vs cool ones), and four camera pairs. That makes 12 blocks and 516 episodes.

**Events after the clean stretch:**

- The 2×2 of camera corruption × real change: `none`, `cam`, `change`, `both`.
- **Shared:** the same colour cast or exposure change on *both* cameras, as a lighting change in the room would cause. Here the peer looks just as shifted, even though the objects didn't change.
- **Peer occluded:** the peer has no view of the object.
- Corruptions: colour cast, exposure, defocus and sensor noise, each at severities 3 and 5.

<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:0.6rem;margin:2rem 0;">
  <figure style="margin:0"><img src="/assets/img_misc/shift-or-change/clean.jpg" alt="Clean crop of a blue pitcher" style="width:100%;border-radius:0.5rem"><figcaption>Clean: 90.7%</figcaption></figure>
  <figure style="margin:0"><img src="/assets/img_misc/shift-or-change/color_cast.jpg" alt="The same crop with a warm colour cast" style="width:100%;border-radius:0.5rem"><figcaption>Colour cast: 89.1%</figcaption></figure>
  <figure style="margin:0"><img src="/assets/img_misc/shift-or-change/exposure.jpg" alt="The same crop under-exposed" style="width:100%;border-radius:0.5rem"><figcaption>Exposure: 88.8%</figcaption></figure>
  <figure style="margin:0"><img src="/assets/img_misc/shift-or-change/defocus.jpg" alt="The same crop defocused" style="width:100%;border-radius:0.5rem"><figcaption>Defocus: 72.3%</figcaption></figure>
  <figure style="margin:0"><img src="/assets/img_misc/shift-or-change/noise.jpg" alt="The same crop with sensor noise" style="width:100%;border-radius:0.5rem"><figcaption>Noise: 80.5%</figcaption></figure>
  <figure style="margin:0"><img src="/assets/img_misc/shift-or-change/change.jpg" alt="A different product: a hand holding a banana" style="width:100%;border-radius:0.5rem"><figcaption>Real change: 90.8%</figcaption></figure>
</div>

Above: one crop from camera A under each camera corruption at severity 5, and a frame from the other half of the products. The percentage is the frozen model's accuracy, without adaptation, on streams of that kind.

**What gets compared.** For every stream I ran three settings after the event: keep adapting, freeze the adapter's state at the event, or switch adaptation off. On top of those I compared policies that pick a setting per stream once the detector fires:

| Policy | Decides by |
|---|---|
| Always adapt | nothing: plain per-camera adaptation |
| Image-quality rule | single camera: adapt if the background pixels' statistics moved (a camera-side change) |
| Switch camera | if A is flagged and B is clean and sees the object, use B's predictions |
| **Peer rule** | adapt if B is *not* flagged (camera fault); don't if B is flagged too (scene change); don't if B has no view |
| Oracle gate | adapt exactly when A's pixels are corrupted |
| Oracle best | the better of adapting and not adapting, per stream (an upper bound) |

I fixed the go/no-go rule before running anything. The study continues only if choosing per stream between adapting and not adapting beats the best fixed setting by at least 1 point, with the 95% bootstrap lower bound above zero.

## 1. Is there anything to decide?

Yes, barely.

| Setting | Accuracy |
|---|---:|
| Never adapt | **86.06%** |
| Always adapt | 85.86% |
| Freeze at the event | 84.86% |
| Oracle best (adapt or not, per stream) | 87.20% |

The oracle beats the best fixed setting by **1.14 points** (95% CI 1.00 to 1.29). That clears the bar I set, but only just. Notice also that the best fixed setting is **no adaptation at all**.

## 2. The premise: adapt on camera changes, not on scene changes

Here is what adapting gains over not adapting, by what happened after the event:

| After the event | Episodes | Adapt − no adaptation |
|---|---:|---:|
| Nothing | 12 | −3.1 pts |
| Camera corrupted | 96 | −2.2 pts |
| Shared lighting change | 48 | −3.0 pts |
| Products changed | 12 | +0.1 pts |
| Products changed + lighting change | 48 | +0.2 pts |
| Products changed + camera corrupted | 96 | +2.6 pts |

The idea needs a positive number in the "camera corrupted" row and a negative one in the "products changed" row. The table shows roughly the opposite. Adapting to a corrupted camera *cost* 2.2 points, and adapting to a real change cost nothing.

The cleanest way to see that the premise fails is the oracle gate. It knows exactly when camera A's pixels are corrupted, adapts then, and otherwise doesn't. It scored **85.92%, below never adapting (86.06%)**. If perfect knowledge of "camera or scene" can't beat doing nothing, no detector of "camera or scene" can, whether it uses a peer camera or not.

## 3. Why adapting costs 3 points when nothing happens

Look at the first row again: adapting cost 3.1 points on streams where **nothing happened**. Same products, no corruption.

That cost comes from the stream's content, not from any shift. Each camera in this setup sees only about half of the 21 products. The adapter's running statistics absorb that narrower class mix, and re-centring the features toward clean statistics then distorts them in a class-dependent way. In a quick check before the main run it was much worse: one camera that saw only 3 products went from 95.8% to 70.3% after adaptation.

With that in mind, the rest of the table makes sense:

- **Corrupted camera, same products (−2.2):** the same ~3-point cost, partly offset by fixing the corruption.
- **Products changed (+0.1):** after the change, the adapter has seen both halves of the products, so its statistics are closer to balanced and the cost mostly disappears. That's my best explanation; I didn't test it directly.
- **Products changed + corrupted (+2.6):** the cost mostly gone, plus a real fix of the corruption.

## 4. Most "camera changes" didn't need fixing

The second problem is that this ViT barely noticed half of the corruptions I gave it. At severity 5, without adaptation:

| Corruption (severity 5) | Accuracy | vs. clean |
|---|---:|---:|
| Colour cast | 89.1% | −1.6 |
| Exposure | 88.8% | −1.9 |
| Sensor noise | 80.5% | −10.2 |
| Defocus | 72.3% | −18.4 |

Colour cast and exposure, which are also the corruptions a lighting change causes, left almost nothing to correct. Only defocus and noise gave the adapter real work, and even there it only clearly helped once the products had changed. With the products unchanged and severe defocus, adapting gained 2.4 points. With the products changed and severe defocus, it gained 11.4.

## 5. The peer rule

| Policy | Accuracy |
|---|---:|
| Never adapt | 86.06% |
| Always adapt | 85.86% |
| Image-quality rule | **86.15%** |
| Switch camera | 86.09% |
| **Peer rule** | 85.85% |
| Oracle gate | 85.92% |
| Oracle best | 87.20% |

The peer rule did no better than always adapting. It was 0.31 points worse than the single-camera image-quality rule (95% CI −0.54 to −0.07). Broken down by stream:

- In the 239 streams where adapting hurt, the peer rule still lost accuracy in **57%**; the image-quality rule did in 46%.
- In the 135 streams where adapting helped, the peer rule kept **48%** of the gain on average; the image-quality rule kept 69%.

The peer camera answers the question "did the world change?" reasonably well. It just isn't the question that decides whether this adapter should run.

The detectors didn't help either. The LSF score fired on only a third of the product changes, *less* often than on streams where nothing happened at all (42%). That makes sense: every new product is perfectly in-distribution frame by frame, and only the *mix* changes. That's why I added the mean-feature drift flag. It caught every product change, but it also fired on **75% of the streams where nothing happened**. My guess is that moving on to new sequences of the same products shifts the mean feature enough to trip it. That noise affects camera B as well, so the peer's "I see a shift too" was often a false alarm.

## Caveats

- **One dataset, one backbone, one adapter.** A ViT-B/16 on object crops is unusually robust to colour and exposure. A CNN with BatchNorm, or a dataset with harsher corruptions, would give the adapter more to fix.
- **Half-class streams are a choice.** They're realistic for a fixed camera, but they are also exactly where this adapter is weakest. With balanced streams, adapting to camera corruption might pay off, and the camera-vs-scene question could come back.
- **Few clusters.** The confidence intervals bootstrap over 12 clusters (3 product splits × 4 camera pairs), and the "nothing happened" and "products changed" rows have only 12 streams each.
- **Oracle event timing.** The settings branch exactly at the event; detection delay (a median of 234 frames) is reported separately, not charged to the policies.

## System requirements

| | |
|---|---|
| **Machine** | NVIDIA DGX Spark: GB10 Grace Blackwell, 128 GB unified CPU/GPU memory; the run added roughly 20 GB to the system's memory use |
| **Data** | DexYCB: 118 GB of archives, about 130 GB extracted; the 224 px crop cache the experiment actually reads is 55 GB |
| **Model** | ViT-B/16 (timm `vit_base_patch16_224.augreg2_in21k_ft_in1k`), frozen, in fp32 |
| **Time** | a few minutes to train the head, compute the reference statistics and fit the detector; about 11.5 minutes per block of 43 streams; **about 2 h 20 min** for all 516 |

## What I'm taking from this

I'm stopping this line of work here. Three things carry over:

1. **Check the premise with an oracle before building the detector.** The oracle gate took one extra column in the analysis, and it settled the question before any clever peer protocol could. If perfect knowledge of the thing you want to detect doesn't improve the decision, the detector doesn't matter.
2. **For forward-only adapters on fixed cameras, the first-order risk is the class mix, not the camera-vs-scene ambiguity.** A camera that sees a narrow slice of the label space will pull a statistics-based adapter off course whether or not anything shifted. A useful adapter for this setting needs to notice that its stream is narrow, and that's a question about the stream, not about the peer.
3. **"The scene changed" isn't out-of-distribution.** New products are in-distribution one frame at a time; only their mix changes. A per-frame OOD score can't see that by design, and a mean-feature drift flag sees it along with every other change in what the camera happens to be looking at.
