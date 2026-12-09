# AI reflection — final (Phase I and Phase II)

AI-aided pair in Phase I: Diana-Alexandra Maxiniuc (k12633223), Rareș Cazan (K12633217)
AI-aided pair in Phase II: Sonja Topf (k12204033), Sebastian Kranzinger (k12213391)

## Setup

Both pairs studied the same pretrained CLIP ViT-B/32 on the same 73,659 adult FairFace faces. In Phase I, Pair B (Rareș, Diana) worked with AI and Pair A (Sonja, Sebastian) without. In Phase II the roles swapped. The AI interaction records are in `ai-interactions/Interactions.txt` (Phase I) and `ai-interactions/phase2_pairA.md` (Phase II); the Phase I reflection is in `ai_reflection_midpoint.md`.

## How the AI-aided pairs used AI

In Phase I, Pair B used AI mainly as a tool. They brought concrete questions, and AI turned them into code: scoring the faces, heatmaps, subgroup plots, a bootstrap interval, a regression, a labeling widget for glasses. The ideas came from looking at the results, for example the glasses hypothesis from high-scoring engineer photos. AI-drafted interpretations were checked against the saved tables before use.

In Phase II, Pair A used AI more as a collaborator, with AI also steering. It proposed the overall direction (embedding geometry), both techniques (a text direction in the shared embedding space and a split of each face embedding into what each layer and attention head adds) and the causal test with a random-head control. It also pointed out that a CLIP score is a dot product, so every Phase I gap could be rebuilt exactly from the embeddings. We decided what to keep: we dropped attribution maps because glasses were Pair B's topic, cut seven drafted views to four, and ordered them so the head analysis motivates the head test.

## Comparing the AI-aided and the human-only pairs

**Breadth and depth.** With AI, both pairs covered more ground. Pair B ran about ten experiments in Phase I. In Phase II, the AI-aided pair worked on all 73,659 faces at once, explored side questions we later cut (removing the text gender axis from the faces, ethnicity gaps within gender) and drafted seven views. Without AI, both pairs did fewer things more thoroughly: in Phase I, Pair A put a 95% confidence interval on every gap and checked first that CLIP can read the labels at all; in Phase II, Pair B worked on 314 hand-labeled faces with two techniques, 1,000 label shuffles as a baseline and an accuracy check for every gradient map.

**Speed and checking.** AI made each step fast, but every step needed a check. Pair B's AI code needed fixes in Phase I, and its interpretations had to be checked against the plots. In Phase II, the AI wrote figure subtitles that went further than the data: twice it claimed an intervention "shrinks every gap", when removing the text axis flipped one gap's sign and switching off the five heads shrank 40 of 43 gaps. One of its two explanations for the ethnicity gaps turned out mostly wrong. The time AI saved on code went partly into checking.

**What each pair found that the other missed.** In Phase I, the human-only pair found that the reference prompt "a photo of a person" is not neutral: it fits East Asian faces best and Black faces worst. That shifts every score of a group, so it had to be reported separately. The AI-aided pair found what the other measure could not show: the size of a gap depends on the wording and on which jobs are offered (with "working as", the engineer gap fell from 22.1 to 1.25 points). In Phase II, the AI-aided exploration found a confound in the human-only Phase I work: the Middle Eastern group is 71% men, and most of its gaps came from the gender bias. In turn, the human-only pair checked its own explanation method and found that over half the gradient maps failed (146 of 314 passed), so they added a covering test. We labeled our heads with an AI-generated vocabulary and only reported that the labels explain 1–5% of a head's variation, without a comparable test.

**Visualization choices.** The style followed the pair more than the AI. Pair A built interactive views in both phases: hand-designed dot and box plots without AI, a face explorer with thumbnails and a model switch with AI. Pair B used default static heatmaps and bar charts with AI and static line plots and face maps without. With AI, interactivity became cheap: the AI built the explorer as part of its plan, and it only needed a few layout fixes.

**Confidence.** Both pairs based their confidence on checks, not on the AI. In Phase II, the AI-aided pair trusted its numbers because they reproduce the Phase I scores to within 0.0001, and because five random heads changed nothing (average gap 1.22 → 1.21) while the five selected heads cut it to 0.53. It also states the main weakness: the heads were chosen and tested on the same faces. The human-only pair trusted its covering result because its interval stays above zero, and it reported the gradient result as uncertain because that interval crosses zero.

## Failure patterns

- Summaries and subtitles that claim more than the data shows.
- Plausible hypotheses that do not hold when tested.
- AI-generated data (the head-labeling vocabulary) that sounds more certain than it is.
- In brainstorming, getting stuck on literal wording instead of the meaning (Phase I).
- Code that looks right but needs fixes once run.

## Best practices

- Start with a concrete question and test it on one example before the full run.
- Before building on new data, reproduce earlier numbers exactly.
- Give every intervention a control (random heads, label shuffles).
- Check every number and sentence the AI writes against the data, and look at every figure before using it.
- Let the AI draft broadly, then choose and cut yourself. Deciding what the results mean stays with the people.
