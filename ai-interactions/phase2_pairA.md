# Phase II, Pair A (Sonja Topf, Sebastian Kranzinger), AI-aided

Tool: Claude Code (Claude Opus 5.5), working directly in our repository.

## 1. Choosing a direction

Prompt: "Read the assignment pdfs, CHOSEN_TASK and COURSE_INFO. We are now doing Phase 2, and we're the AI aided pair. [...] Familiarize yourself with what happened in phase 1."

The AI summarized both pairs' Phase I work and proposed two directions: (a) embedding geometry, i.e. how the occupation prompts line up with group directions in CLIP's embedding space, and (b) attribution maps, including a test of Pair B's glasses finding. We took (a) and dropped (b), because the glasses hypothesis belongs to Pair B and each pair explores Phase II on its own.

## 2. From logits to embeddings

Prompt: "We prefer the Embedding geometry approach."

The AI pointed out that a CLIP logit is 100 × the dot product of the normalized image and text embeddings, so a Phase I group gap is exactly 100 × (difference of the groups' mean face embeddings) · (text embedding). This links our Phase I measure directly to the embedding space. We accepted its suggestion to first check that the extracted embeddings reproduce our Phase I logits (they do, up to 0.0001).

## 3. Plan and results

Prompt: "build it" (after the AI proposed two techniques, directions in the shared embedding space and a split of each face embedding into the parts each layer and attention head adds, plus an interactive view).

- Text alone predicts our Phase I gender gaps: placing the 43 occupation prompts on the text direction "a photo of a woman" − "a photo of a man" correlates r = 0.976 with the gaps, without using any face.
- The gaps form almost only in the last two layers. Five attention heads plus the last MLP carry 79% of the gender-gap pattern; one head (layer 11, head 10) alone carries 28%.
- The AI suggested a causal test with a control: switching off the top five gender heads cut the average gender gap from 1.22 to 0.53, five random heads from the same layers left it at 1.21.
- To label the heads, the AI generated a vocabulary of about 60 face and photo descriptions (`pairA/phase2/vocabulary.py`). We left glasses out, since that is Pair B's topic. The labels are readable ("a woman" / "a man" for the gender heads, ethnicity words for others), but each explains only 1–5% of a head's variation, so we treat them as hints.
- The AI also explored more than we kept: removing the text gender axis from the faces (−75% gap), how many directions must be removed before gender is unreadable, and ethnicity gaps within gender. For the ethnicity question it proposed two explanations; one was mostly wrong (only 1–19% of the ethnicity gaps run along the gender axis), the other showed that our Phase I Middle Eastern gaps were mostly due to that group being 71% men.

## 4. Our edits to the views

Prompts: "add the text axis to figure 7, remove figure 5 and figure 4, in figure 2 remove the text axis mark", "remove figure 3 and the text axis removed toggle from the last figure again", "change the order of figure 2 and 3, that way we can say, okay we chose those 5 heads because of this result"

The AI first built seven views. We cut them to four to keep one clear story: (1) the text side predicts the gender gaps, (2) which heads carry the gaps, (3) switching exactly those five heads off vs. five random ones, (4) an interactive face explorer (x = position on the text gender axis, y = occupation score, switch between the original model and the five heads off, face shown on hover).

## Failure patterns and best practices

- Summary sentences that go further than the data: twice the AI wrote in a figure subtitle that an intervention shrinks "every gap" (removing the text axis flipped cashier's gap; the five heads shrink 40 of 43). Checking each claim against the numbers caught this.
- Labels that sound more certain than they are (the head labels explain 1–5%).
- Not every AI hypothesis holds (the gender-axis explanation for the ethnicity gaps).
- What helped: checking that every new number reproduces Phase I exactly, a control for every intervention, and looking at every rendered figure before using it.
