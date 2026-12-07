---
title: "Refining AI Video Drafts Didn't Pay Off: 96 Clips, Two Finishes, One Blind Rater"
short_title: "Refining AI video drafts didn't pay off"  # shown on the home page
description: "I generated 96 short clips with Wan 2.2, finished every one two ways (plain upscale vs. SeedVR2 refinement), and rated them blind. Refinement made clips sharper but not more usable. What decides whether a seller gets a usable shot is the draft, and fixing a broken first frame was not enough on its own."
tags: [video-generation, diffusion, negative-results]
---

Open video models are now good enough that a small seller could plausibly commission a product shot from one: a tea pour, a soda can in ice, a hand turning a packet toward the camera. The usual recipe is to generate a cheap low-resolution draft, then spend more compute "finishing" it with a learned video refiner. That second step costs about as much GPU time as the draft itself, so I wanted to know whether it is worth predicting **which** drafts deserve it.

The short answer is no, and not for the reason I expected.

<div class="callout" markdown="1">
**TL;DR.** On 96 Wan 2.2 drafts, refining with SeedVR2-3B did not make more clips acceptable than a plain Lanczos upscale (86.5% either way). Refining everything was slightly *worse* (84.4%): the refiner sharpened detail but added more motion artifacts (23 introduced vs. 7 fixed). Even a perfect oracle choosing which half to refine gains only 3 points, from 3 clips. What decides whether a seller gets a usable shot is the draft. One brief failed on all four seeds because its reference image showed the can already open. Fixing that image made the clips act out the right story, but still produced zero usable takes out of four.
</div>

## The setup

The pipeline has three stages, all with Apache-2.0 models running locally in ComfyUI:

1. **Reference still**: Qwen-Image 2512 (50 steps) renders the first frame from a text description.
2. **Draft**: Wan 2.2 14B image-to-video (fp8, with the 4-step lightx2v LoRA) animates it: 832×480, 81 frames, 16 fps (about 5 seconds).
3. **Finish**: every draft is finished **twice** from the *same decoded pixels*:
   - **Lanczos**: a plain 1.5× resize to 1248×720.
   - **SeedVR2**: SeedVR2-3B one-step refinement to 1248×720, with LAB colour matching.

   Both use identical x264 settings, so the only difference between the two finals is the refiner.

I wrote **24 briefs** across 8 product/scene groups (tea, soda, kitchen, an elderly man, a city street, books, nature, pottery). Each is tagged with what tends to break video models: hands, liquids, faces, text, camera motion. Every brief got **4 seeds**, for **96 drafts and 192 finals**.

Then I rated all 192 clips blind. The review page shows one clip at a time next to its brief and reference image. The first pass shows one randomly chosen version of every draft, and the second pass shows the other version, so the two versions of a draft never appear back to back. For each clip I marked it acceptable or not and flagged motion, identity or text errors.

When it works, Wan 2.2 is genuinely good. These four passed in both versions with no errors flagged:

<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0.8rem;margin:2rem 0;">
  <figure style="margin:0"><video src="/assets/video/wan-refine/tea_pour.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video><figcaption>Tea pour: continuous stream, steam, the cup stays put.</figcaption></figure>
  <figure style="margin:0"><video src="/assets/video/wan-refine/fry_orbit.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video><figcaption>Camera orbit around frying eggs.</figcaption></figure>
  <figure style="margin:0"><video src="/assets/video/wan-refine/rain_puddle.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video><figcaption>Rain ripples over a neon reflection.</figcaption></figure>
  <figure style="margin:0"><video src="/assets/video/wan-refine/shop_sign.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video><figcaption>Push-in on a painted sign; the lettering holds.</figcaption></figure>
</div>

## 1. Does refinement make clips more usable?

With a budget to refine half the drafts (48), here is the share of all 96 that ended up acceptable under each strategy:

| Strategy | Acceptable |
|---|---:|
| Refine nothing (Lanczos only) | 86.5% |
| Refine a random half | 85.4% |
| Refine the blurriest half | 86.5% |
| **Refine the best possible half (oracle)** | **89.6%** |
| Refine everything (twice the budget) | 84.4% |

The oracle beats "refine the blurriest half" by **3.1 points** (95% bootstrap CI over briefs: +1.0 to +11.5). That interval technically excludes zero, but the gain comes from exactly **three clips** that went from unacceptable to acceptable. Five went the other way. With a single rater, a three-clip swing is about the size of rating noise, and an oracle is by construction allowed to exploit that noise. Blurriness was no help at all as a predictor: blurriest half minus random was +1.0 points, with a CI from −4.7 to +4.2.

So there is almost nothing for a "should I refine this?" predictor to learn.

## 2. What the refiner actually does

SeedVR2 clearly adds detail. At the same encoder quality, its finals are about 40% larger (median 4.9 MB vs. 3.5 MB), and you can see it in the grass and fur below. The problem is that it is applied frame by frame in short windows, and the extra detail does not always stay put from one frame to the next:

<figure>
<video src="/assets/video/wan-refine/dog_field_compare.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video>
<figcaption>Same draft, two finishes. I rated the Lanczos version (left) acceptable and the SeedVR2 version (right) not, for motion. Three of the four dog seeds flipped this way.</figcaption>
</figure>

Across all 96 pairs, refinement **fixed** 7 motion errors and 4 text errors, but **introduced** 23 motion errors and 1 text error. The nature group (a running dog, a river) went from 12/12 acceptable to 9/12. It isn't all bad. This soda can is one of the three clips refinement rescued:

<figure>
<video src="/assets/video/wan-refine/can_dolly_compare.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video>
<figcaption>One of the three rescues: I rated the Lanczos version (left) unacceptable for motion and the SeedVR2 version (right) acceptable.</figcaption>
</figure>

Three rescues against five losses, though, is not a trade worth paying for.

## 3. The seller's view: does any take work?

Acceptance rate over 96 clips is the researcher's number. A seller commissioning a shot cares about something simpler: **if I pay for N attempts at my brief, do I get at least one I can use?** Using the Lanczos ratings, here is brief coverage at each seed budget, averaged over every subset of seeds of that size:

| Seeds per brief | Briefs with ≥1 usable take | Coverage |
|---|---:|---:|
| 1 | 20.75 / 24 | 86.5% |
| 2 | 22.17 / 24 | 92.4% |
| 3 | 22.75 / 24 | 94.8% |
| 4 | 23.00 / 24 | 95.8% |

The second attempt is worth the most (+1.4 briefs), the third much less (+0.6), and the fourth barely anything (+0.25). The briefs that fall short split into two kinds:

- **A retry helps**: chalkboard writing and a woman tasting soup (2/4 usable), the soda-can dolly and the tea packet (3/4). The glaze dip was rescued by a single seed out of four.
- **A retry repeats the same failure**: opening the soda can, **0/4**.

## 4. The brief that could never work

When I rated the can-opening clips, the problem was obvious from the first frame: the reference image already showed an **open** can, with the tab up and the hole visible. Wan then has to animate "the finger pulls the tab and the can opens" starting from a can that is already open. It improvises, sometimes by adding a second hand from nowhere to pull an already-pulled tab.

<figure>
<video src="/assets/video/wan-refine/can_open_fail.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video>
<figcaption>All four seeds failed. Neither finish can fix a premise the first frame has already broken.</figcaption>
</figure>

Reseeding can't fix that, and neither can refining. So I regenerated only the reference, with the same brief, the same four seeds and the same settings everywhere else. Getting Qwen-Image to draw a *closed* can was harder than I expected: any mention of the "ring pull" pushed it toward an open one, and I needed a negative prompt ("opened can, hole in lid, raised tab…") before the lid came out sealed.

<figure>
<img src="/assets/video/wan-refine/can_open_refs.jpg" alt="Left: the original reference with the can already open. Right: the regenerated reference with a sealed can and a flat tab.">
<figcaption>The only thing that changed between the two runs.</figcaption>
</figure>

**Result: still 0 of 4 usable**, in both the Lanczos and SeedVR2 versions. But the clips failed differently:

<figure>
<video src="/assets/video/wan-refine/can_open_compare.mp4" autoplay muted loop playsinline preload="metadata" style="width:100%;border-radius:0.6rem"></video>
<figcaption>Same seed (1003), different first frame. Left: a second hand reaches in to pull a tab that is already up. Right: the can starts sealed and a finger really does open it, but the hand holding the can lets go and turns into the hand pulling the tab, and no foam appears.</figcaption>
</figure>

- **The premise is fixed.** In all four seeds the can starts sealed, a finger lifts the tab, and the can is open by the end. With the original reference, none of them could show that.
- **The hands are not.** In two seeds I flagged motion errors: the gripping hand releases the can and becomes the pulling hand. A one-handed close-up of a two-handed action is a hard thing for Wan 2.2 to keep consistent.
- **The foam never comes.** The other two seeds open cleanly but show no foam at all, which the brief asks for. Ironically, the open-can reference produced foam easily. It had nothing else to animate.

So for this brief, fixing the starting image was necessary but not sufficient. It turned a premise that could never work into a hand-object interaction that Wan 2.2 gets almost right. Four seeds weren't enough to get it all the way. One honest caveat: this comparison wasn't fully blind, because the new reference image was shown next to each clip, so I knew which clips were the rerun.

## System requirements

Everything above ran on a single desktop-class machine:

| | |
|---|---|
| **Machine** | NVIDIA DGX Spark: GB10 Grace Blackwell, 20-core Arm CPU (Cortex-X925 + A725) |
| **Memory** | 128 GB unified CPU/GPU memory; about 47 GB in use, system-wide, while drafting with Wan 2.2 |
| **Disk for models** | about 73 GB: Wan 2.2 I2V high- and low-noise experts (14 GB each, fp8) + LoRAs + UMT5 text encoder; Qwen-Image 2512 (20 GB fp8) + Qwen2.5-VL text encoder (9 GB); SeedVR2-3B (6.4 GB fp16) |
| **Software** | ComfyUI 0.46, PyTorch 2.14 with CUDA 13.0, Python 3.12 (the `python3.12-dev` headers are needed, because Triton compiles kernels at runtime) |
| **Outputs** | about 2 GB for all drafts and finals (1.2 GB of it is the near-lossless drafts) |

And how long each stage took:

| Stage | Per item | For the whole study |
|---|---:|---:|
| Reference still (Qwen-Image, 50 steps, 1664×960) | ~4 min | ~1.7 h (26 images) |
| Draft (Wan 2.2, 4 steps, 81 frames) | ~96 s | ~2.6 h (96 drafts) |
| Both finals (Lanczos + SeedVR2-3B) | ~88 s | ~2.3 h (96 pairs) |
| Blind rating (192 clips) | median 8.5 s | one long afternoon |

A few practical notes:

- **Unified memory is the reason this was easy.** Wan 2.2's two 14B experts, the text encoder, the VAE and SeedVR2 all fit with room to spare, so nothing had to be offloaded. On a discrete GPU with 24 GB, you would be relying on ComfyUI's offloading or smaller quantizations. I didn't test that, so I can't give you numbers.
- **The 4-step LoRA is what makes four seeds per brief affordable.** At about 1.5 minutes per draft, a full 96-draft sweep fits comfortably in an afternoon.
- **Refinement doubles the cost per clip** (draft plus finish). Given the results above, I'd spend that budget on a second seed instead.

## Caveats

- **One rater (me)**, binary acceptability, and a fast pace (8.5 s median per clip). Subtle flicker is easy to miss at that speed. A second rater on the eight clips whose verdict changed would be the cheapest way to check those flips.
- **One refiner, one configuration.** SeedVR2-3B at one step with LAB colour matching. The 7B model or a different temporal window might behave differently.
- **The sealed-can follow-up is one brief, four seeds, and not fully blind.** It shows that the failure changed. It can't tell you how often a fixed reference rescues a brief.
- **24 briefs is small.** The bootstrap is over briefs, so the confidence intervals are honest but wide.

## What I'd do next

The useful thing to predict is not "will refinement help this clip?" but **"is this brief going to work at all?"** Part of that is cheap: is the first frame consistent with the motion? That check is one image and a question to a vision-language model, before any video compute is spent, and it would have caught the open can. The sealed-can rerun shows it isn't the whole story, though. Some briefs, like a two-handed action filmed with one hand in frame, are hard for the video model whatever the first frame shows. Flagging those before rendering, and rewriting them (both hands in frame, or a cut after the tab lifts), is where I'd put the effort rather than into refinement.
