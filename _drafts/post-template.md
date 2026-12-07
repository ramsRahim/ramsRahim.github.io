---
# HOW TO PUBLISH: copy this file to _posts/YYYY-MM-DD-your-slug.md
# (e.g. _posts/2026-12-01-what-i-learned-at-ebay.md), edit, commit, push.
# Files in _drafts/ are never published.
title: "Your Post Title Here"
short_title: "Short title"           # optional; shown in the home page's writing list
description: "One-sentence summary. Shown under the title, on the blog list, and in link previews."
tags: [research, multimodal]        # optional; becomes filter chips on /blog/
image: /assets/img_papers/locar.png # optional cover image (also used for link previews)
image_caption: "Optional caption for the cover image."
math: true                          # optional; set true to render LaTeX with KaTeX
---

The first paragraph gets a decorative drop cap, so open with a strong sentence.
Write in plain Markdown — **bold**, *italic*, [links](https://example.com), and `inline code` all work.

## Section heading

Regular paragraphs are set in a serif typeface for comfortable long-form reading.

> Blockquotes are good for a key takeaway or a quote from a paper.

### Math

Inline math uses double dollars: $$\mathrm{sim}(q, r) = \frac{q^\top r}{\lVert q \rVert \lVert r \rVert}$$.
A display equation goes on its own line with blank lines around it:

$$
\mathcal{L} = -\sum_{i} \log \frac{\exp(s_{ii}/\tau)}{\sum_j \exp(s_{ij}/\tau)}
$$

### Code

```python
import torch

def cosine(q, r):
    return torch.nn.functional.cosine_similarity(q, r, dim=-1)
```

### Figures

<figure>
  <img src="/assets/img_papers/wasp_rpccl.png" alt="RPCCL curriculum overview">
  <figcaption>Figure 1. Wrap images in a figure to get a caption.</figcaption>
</figure>

<div class="callout" markdown="1">
**Callout:** use a `<div class="callout" markdown="1">` for side notes or TL;DRs.
</div>

| Backbone | Recall@1 |
|----------|---------:|
| CLIP     | 41.2     |
| SigLIP2  | 47.9     |

Footnotes work too.[^1]

[^1]: Like this one.
